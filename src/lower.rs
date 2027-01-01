//! Meganeura's [`Graph`] lowered to the graph of `npu`.
//!
//! A graph lowers node by node. Composites `npu` has no operation for are
//! decomposed first ([`Graph::decompose_where`]), so a graph lowers when
//! `npu` has every primitive left, as it has those of every model of
//! Meganeura. Values keep their shapes: where `npu` wants heads as a
//! dimension of their own, a reshape goes in or out, made only when a value
//! is read in another shape. Positions that rope and causal attention fix
//! become constants, so a prompt read at once takes the rope and attention
//! of `npu` as decoding does. The caches [`Op::CacheWrite`] writes become
//! states of the session, and the weights of products are stored
//! transposed, the way NPUs read them.
//!
//! Nothing here knows which device runs the result: the NPU and the CPU
//! take the same graph.

use std::collections::HashMap;

use meganeura::graph::{DType, Graph, MatMulBatch, MatMulTranspose, Node, NodeId, Op, OpClass};

use crate::Precision;

/// What reads a parameter.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Role {
    /// A product, as weights stored transposed.
    Transposed,
    /// A product or a lookup, as a matrix of weights.
    Matrix,
    /// A norm, as weights.
    Norm,
    /// A write in place, as a cache.
    Cache,
    /// Anything else.
    Value,
}

impl Role {
    /// How input `index` of `op` reads its value.
    fn of(op: &Op, index: usize) -> Self {
        match (op, index) {
            (
                &Op::MatMul {
                    transpose: MatMulTranspose::None,
                    batch: MatMulBatch::Plain,
                    addend: false,
                },
                1,
            ) => Self::Transposed,
            (
                &Op::MatMul {
                    transpose: MatMulTranspose::B,
                    batch: MatMulBatch::Plain,
                    addend: false,
                },
                1,
            )
            | (&Op::Embedding, 1) => Self::Matrix,
            (&Op::RmsNorm { .. }, 1) => Self::Norm,
            (&Op::CacheWrite, 1) => Self::Cache,
            _ => Self::Value,
        }
    }
}

/// How the values of a parameter reach the session: in `dtype`, as rows of
/// `columns`, from `[rows, columns]` transposed if `transposed`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Binding {
    pub dtype: npu::DType,
    pub transposed: Option<[usize; 2]>,
    pub columns: usize,
}

impl Binding {
    /// The bytes `npu` stores for `data`, laid out as the graph shapes the
    /// parameter.
    pub fn store(&self, data: &[f32]) -> Vec<u8> {
        let transposed;
        let data = match self.transposed {
            Some([rows, columns]) => {
                transposed = (0..columns * rows)
                    .map(|i| data[i % rows * columns + i / rows])
                    .collect::<Vec<f32>>();
                &transposed[..]
            }
            None => data,
        };
        fn bytes<T: Copy>(values: &[T]) -> Vec<u8> {
            let bytes = values.as_ptr() as *const u8;
            unsafe { std::slice::from_raw_parts(bytes, size_of_val(values)) }.to_vec()
        }
        match self.dtype {
            npu::DType::F32 => bytes(data),
            npu::DType::BF16 => {
                let values: Vec<npu::Bf16> = data.iter().map(|&v| npu::Bf16::from_f32(v)).collect();
                bytes(&values)
            }
            npu::DType::F16 => {
                let values: Vec<npu::F16> = data.iter().map(|&v| npu::F16::from_f32(v)).collect();
                bytes(&values)
            }
            npu::DType::Q8 => npu::quantize_q8(data, self.columns),
            npu::DType::Q4 | npu::DType::P4 | npu::DType::U32 => {
                unreachable!("no parameter is lowered to {:?}", self.dtype)
            }
        }
    }
}

/// Whether `npu` has an operation for a composite.
fn lowers(node: &Node) -> bool {
    match node.op {
        Op::Silu | Op::SwiGLU | Op::Gelu | Op::GeluErf => true,
        Op::RmsNorm { .. } | Op::LayerNorm { .. } => true,
        // Positions given or fixed, but not both.
        Op::RoPE {
            pos_offset,
            freq_factors,
            ..
        } => !freq_factors && (pos_offset == 0 || node.inputs.len() == 1),
        Op::CausalAttention { .. }
        | Op::FullAttention { .. }
        | Op::CrossAttention { .. }
        | Op::MultiHeadAttn { .. } => true,
        Op::CachedAttention { .. } => node.ty.shape[0] == 1,
        _ => false,
    }
}

/// The function of each value an op is, if it is one.
fn unary(op: &Op) -> Option<npu::Unary> {
    use npu::Unary as U;
    Some(match *op {
        Op::Neg => U::Neg,
        Op::Abs => U::Abs,
        Op::Exp => U::Exp,
        Op::Log => U::Log,
        Op::Recip => U::Recip,
        Op::Sqrt => U::Sqrt,
        Op::Rsqrt => U::Rsqrt,
        Op::Erf => U::Erf,
        Op::Sin => U::Sin,
        Op::Cos => U::Cos,
        Op::Tanh => U::Tanh,
        Op::Sigmoid => U::Sigmoid,
        Op::Relu => U::Relu,
        Op::Silu => U::Silu,
        Op::Gelu => U::GeluTanh,
        Op::GeluErf => U::Gelu,
        _ => return None,
    })
}

/// A graph on its way to `npu`.
struct Lowering {
    g: npu::Graph,
    /// What reads each value.
    roles: Vec<Option<Role>>,
    /// The value of each node, in the shape `npu` made it in.
    values: Vec<Option<npu::NodeId>>,
    /// Reshapes made, by value and shape.
    reshapes: HashMap<(npu::NodeId, Vec<usize>), npu::NodeId>,
    /// Fixed positions made.
    positions: HashMap<u32, npu::NodeId>,
}

impl Lowering {
    /// The value of `id` in `shape`.
    fn shaped(&mut self, id: NodeId, shape: &[usize]) -> npu::NodeId {
        let value = self.values[id as usize].expect("lowered before its users");
        if self.g.node(value).ty.shape == shape {
            return value;
        }
        let key = (value, shape.to_vec());
        if let Some(&reshape) = self.reshapes.get(&key) {
            return reshape;
        }
        let reshape = self.g.reshape(value, shape);
        self.reshapes.insert(key, reshape);
        reshape
    }

    /// A fixed position.
    fn position(&mut self, pos: u32) -> npu::NodeId {
        let g = &mut self.g;
        *self
            .positions
            .entry(pos)
            .or_insert_with(|| g.constant(&[1], &[pos]))
    }

    /// The value of `id` as the graph shapes it.
    fn value(&mut self, graph: &Graph, id: NodeId) -> npu::NodeId {
        self.shaped(id, &graph.node(id).ty.shape)
    }

    /// The `npu` value of a node whose inputs are lowered, if `npu` has an
    /// operation for it. `parameter` makes parameters.
    fn node(
        &mut self,
        graph: &Graph,
        node: &Node,
        parameter: &mut dyn FnMut(&mut npu::Graph, &str) -> Option<npu::NodeId>,
    ) -> Option<npu::NodeId> {
        let shape = &node.ty.shape[..];
        let input = |i: usize| node.inputs[i];
        let same = node.inputs.iter().all(|&i| graph.node(i).ty.shape == shape);
        let floats = (node.inputs.iter()).all(|&i| graph.node(i).ty.dtype == DType::F32);
        let input_shape = |i: usize| &graph.node(input(i)).ty.shape[..];
        if let Some(f) = unary(&node.op).filter(|_| floats) {
            let x = self.value(graph, input(0));
            return Some(self.g.unary(f, x));
        }
        let value = match node.op {
            Op::Input { ref name } => {
                let dtype = match node.ty.dtype {
                    DType::F32 => npu::DType::F32,
                    DType::U32 => npu::DType::U32,
                    _ => return None,
                };
                self.g.input(name, npu::TensorType::new(shape, dtype))
            }
            Op::Parameter { ref name } => parameter(&mut self.g, name)?,
            Op::Constant { ref data } if node.ty.dtype == DType::F32 => {
                self.g.constant(shape, data)
            }
            Op::Embedding => {
                let (ids, table) = (self.value(graph, input(0)), self.values[input(1) as usize]?);
                self.g.gather(table, ids)
            }
            // Products with an addend are composites, decomposed by now.
            Op::MatMul {
                transpose,
                batch: batch @ (MatMulBatch::Plain | MatMulBatch::Batched),
                addend: false,
            } => {
                let a = self.value(graph, input(0));
                let b = graph.node(input(1));
                match transpose {
                    MatMulTranspose::None => {
                        let stored = batch == MatMulBatch::Plain
                            && matches!(b.op, Op::Parameter { .. })
                            && self.roles[b.id as usize] == Some(Role::Transposed);
                        match stored {
                            true => self.g.matmul_bt(a, self.values[b.id as usize]?),
                            false => {
                                let b = self.value(graph, b.id);
                                self.g.matmul(a, b)
                            }
                        }
                    }
                    MatMulTranspose::B => {
                        let b = self.value(graph, b.id);
                        self.g.matmul_bt(a, b)
                    }
                    MatMulTranspose::A => {
                        let rank = input_shape(0).len();
                        let mut perm: Vec<usize> = (0..rank).collect();
                        perm.swap(rank - 2, rank - 1);
                        let a = self.g.permute(a, &perm);
                        let b = self.value(graph, b.id);
                        self.g.matmul(a, b)
                    }
                }
            }
            Op::Add | Op::Mul if same => {
                let (a, b) = (self.value(graph, input(0)), self.value(graph, input(1)));
                match node.op {
                    Op::Add => self.g.add(a, b),
                    _ => self.g.mul(a, b),
                }
            }
            Op::SwiGLU if same => {
                let (gate, up) = (self.value(graph, input(0)), self.value(graph, input(1)));
                let gate = self.g.unary(npu::Unary::Silu, gate);
                self.g.mul(gate, up)
            }
            Op::Scale { factor } if floats => {
                let x = self.value(graph, input(0));
                self.g.affine(x, factor, 0.0)
            }
            Op::Offset { value } if floats => {
                let x = self.value(graph, input(0));
                self.g.affine(x, 1.0, value)
            }
            Op::SumInner | Op::MaxInner | Op::SumAll if floats => {
                let (f, x) = match node.op {
                    Op::MaxInner => (npu::Reduce::Max, self.value(graph, input(0))),
                    Op::SumInner => (npu::Reduce::Sum, self.value(graph, input(0))),
                    _ => {
                        let count = graph.node(input(0)).ty.num_elements();
                        (npu::Reduce::Sum, self.shaped(input(0), &[1, count]))
                    }
                };
                self.g.reduce(f, x)
            }
            Op::Fill { value } if node.ty.dtype == DType::F32 => {
                let one = self.g.constant(&vec![1; shape.len()], &[value]);
                self.g.broadcast(one, shape)
            }
            Op::RmsNorm { eps } => {
                let (x, w) = (self.value(graph, input(0)), self.value(graph, input(1)));
                self.g.rms_norm(x, w, eps)
            }
            Op::LayerNorm { eps } if floats => {
                let x = self.value(graph, input(0));
                let (w, b) = (self.value(graph, input(1)), self.value(graph, input(2)));
                self.g.layer_norm(x, w, b, eps)
            }
            Op::RoPE {
                theta,
                head_dim,
                pos_offset,
                ..
            } if lowers(node) => {
                let (head, &[rows, width]) = (head_dim as usize, shape) else {
                    return None;
                };
                let x = self.shaped(input(0), &[rows, width / head, head]);
                let pos = match node.inputs.get(1) {
                    Some(&pos) => self.shaped(pos, &[1]),
                    None => self.position(pos_offset),
                };
                self.g.rope(x, pos, theta)
            }
            Op::CacheWrite => {
                let state = self.values[input(1) as usize]?;
                let npu::Op::State { .. } = self.g.node(state).op else {
                    return None;
                };
                let mut row = self.g.node(state).ty.shape.clone();
                row[0] = 1;
                let value = self.shaped(input(0), &row);
                let pos = self.shaped(input(2), &[1]);
                self.g.write(state, value, pos)
            }
            Op::CausalAttention {
                num_heads,
                num_kv_heads,
                head_dim,
            }
            | Op::CachedAttention {
                num_heads,
                num_kv_heads,
                head_dim,
            } if lowers(node) => {
                let [heads, kv_heads, head] =
                    [num_heads, num_kv_heads, head_dim].map(|v| v as usize);
                let (tokens, rows) = (shape[0], graph.node(input(1)).ty.shape[0]);
                let q = self.shaped(input(0), &[tokens, heads, head]);
                let k = self.shaped(input(1), &[rows, kv_heads, head]);
                let v = self.shaped(input(2), &[rows, kv_heads, head]);
                // Causal attention starts at the first row, cached attention
                // at the position it is given.
                let pos = match node.inputs.get(3) {
                    Some(&pos) => self.shaped(pos, &[1]),
                    None => self.position(0),
                };
                self.g.attention(q, k, v, pos)
            }
            Op::FullAttention {
                num_heads,
                num_kv_heads,
                head_dim,
            }
            | Op::CrossAttention {
                num_heads,
                num_kv_heads,
                head_dim,
            }
            | Op::MultiHeadAttn {
                num_heads,
                num_kv_heads,
                head_dim,
                ..
            } if floats => {
                let [heads, kv_heads, head] =
                    [num_heads, num_kv_heads, head_dim].map(|v| v as usize);
                let (tokens, rows) = (shape[0], input_shape(1)[0]);
                let q = self.shaped(input(0), &[tokens, heads, head]);
                let k = self.shaped(input(1), &[rows, kv_heads, head]);
                let v = self.shaped(input(2), &[rows, kv_heads, head]);
                self.g.full_attention(q, k, v)
            }
            Op::Conv2d {
                in_channels,
                in_h,
                in_w,
                out_channels,
                kernel_h,
                kernel_w,
                stride,
                padding_h,
                padding_w,
            } if floats => {
                let [c, h, w, o, kh, kw] =
                    [in_channels, in_h, in_w, out_channels, kernel_h, kernel_w].map(|v| v as usize);
                let batch = graph.node(input(0)).ty.num_elements() / (c * h * w);
                let x = self.shaped(input(0), &[batch, c, h, w]);
                let kernel = self.shaped(input(1), &[o, c, kh, kw]);
                let (stride, padding) = (
                    [stride as usize; 2],
                    [padding_h, padding_w].map(|p| p as usize),
                );
                self.g.conv(x, kernel, stride, padding, 1)
            }
            Op::Conv2dDw {
                channels,
                in_h,
                in_w,
                kernel_h,
                kernel_w,
                stride,
                padding_h,
                padding_w,
            } if floats => {
                let [c, h, w, kh, kw] =
                    [channels, in_h, in_w, kernel_h, kernel_w].map(|v| v as usize);
                let batch = graph.node(input(0)).ty.num_elements() / (c * h * w);
                let x = self.shaped(input(0), &[batch, c, h, w]);
                let kernel = self.shaped(input(1), &[c, 1, kh, kw]);
                let (stride, padding) = (
                    [stride as usize; 2],
                    [padding_h, padding_w].map(|p| p as usize),
                );
                self.g.conv(x, kernel, stride, padding, c)
            }
            Op::MaxPool2d {
                channels,
                in_h,
                in_w,
                kernel_h,
                kernel_w,
                stride,
                padding,
            } if floats => {
                let [c, h, w] = [channels, in_h, in_w].map(|v| v as usize);
                let batch = graph.node(input(0)).ty.num_elements() / (c * h * w);
                let x = self.shaped(input(0), &[batch, c, h, w]);
                let window = [kernel_h as usize, kernel_w as usize];
                let [stride, padding] = [stride, padding].map(|v| [v as usize; 2]);
                self.g.max_pool(x, window, stride, padding)
            }
            Op::Concat {
                channels_a,
                channels_b,
                spatial,
            } if floats => {
                let [a, b, spatial] = [channels_a, channels_b, spatial].map(|v| v as usize);
                let batch = graph.node(input(0)).ty.num_elements() / (a * spatial);
                let x = self.shaped(input(0), &[batch, a, spatial]);
                let y = self.shaped(input(1), &[batch, b, spatial]);
                self.g.concat(&[x, y], 1)
            }
            Op::SplitA {
                channels_a,
                channels_b,
                spatial,
            }
            | Op::SplitB {
                channels_a,
                channels_b,
                spatial,
            } if floats => {
                let [a, b, spatial] = [channels_a, channels_b, spatial].map(|v| v as usize);
                let batch = graph.node(input(0)).ty.num_elements() / ((a + b) * spatial);
                let x = self.shaped(input(0), &[batch, a + b, spatial]);
                match node.op {
                    Op::SplitA { .. } => self.g.slice(x, 1, 0, a),
                    _ => self.g.slice(x, 1, a, b),
                }
            }
            Op::BroadcastInner { inner } if floats => {
                let len = graph.node(input(0)).ty.num_elements();
                let x = self.shaped(input(0), &[len, 1]);
                self.g.broadcast(x, &[len, inner as usize])
            }
            Op::BroadcastTo if floats && graph.node(input(0)).ty.shape.len() == shape.len() => {
                let x = self.value(graph, input(0));
                self.g.broadcast(x, shape)
            }
            Op::BiasAdd | Op::BiasMul if floats => {
                let columns = graph.node(input(1)).ty.num_elements();
                let rows = node.ty.num_elements() / columns;
                let x = self.shaped(input(0), &[rows, columns]);
                let bias = self.shaped(input(1), &[1, columns]);
                let bias = self.g.broadcast(bias, &[rows, columns]);
                match node.op {
                    Op::BiasAdd => self.g.add(x, bias),
                    _ => self.g.mul(x, bias),
                }
            }
            Op::Permute { ref perm } if floats => {
                let x = self.value(graph, input(0));
                self.g.permute(x, perm)
            }
            Op::Transpose if floats && shape.len() >= 2 => {
                let mut perm: Vec<usize> = (0..shape.len()).collect();
                perm.swap(shape.len() - 2, shape.len() - 1);
                let x = self.value(graph, input(0));
                self.g.permute(x, &perm)
            }
            Op::Identity | Op::Materialize | Op::StopGradient => self.values[input(0) as usize]?,
            _ => return None,
        };
        Some(value)
    }
}

/// A graph of `npu`, with how each parameter of the graph it came from is
/// bound.
pub(crate) struct Lowered {
    pub graph: npu::Graph,
    pub bindings: HashMap<String, Binding>,
}

/// Lowers `graph` with its matrices stored as `precision` says, decomposing
/// the composites `npu` has no operation for. The error is the operations
/// that are left without one.
pub(crate) fn lower(graph: &Graph, precision: Precision) -> Result<Lowered, Vec<String>> {
    let graph = &graph.decompose_where(|n| n.op.class() == OpClass::Composite && !lowers(n));
    let nodes = graph.nodes();
    // What reads each value: parameters read in two ways are values.
    let mut roles = vec![None; nodes.len()];
    for node in nodes {
        for (index, &input) in node.inputs.iter().enumerate() {
            let role = Role::of(&node.op, index);
            let slot = &mut roles[input as usize];
            *slot = match *slot {
                Some(other) if other != role => Some(Role::Value),
                _ => Some(role),
            };
        }
    }
    // An output is read as the graph shapes it: a parameter that is one
    // is stored that way, whatever else reads it. A cache stays the state
    // it has to be, and is read as such.
    for &output in graph.outputs() {
        let slot = &mut roles[output as usize];
        if *slot != Some(Role::Cache) {
            *slot = Some(Role::Value);
        }
    }
    // Caches attention reads, by head.
    let mut cache_heads = HashMap::new();
    for node in nodes {
        if let Op::CachedAttention {
            num_kv_heads,
            head_dim,
            ..
        } = node.op
        {
            for &kv in &node.inputs[1..3] {
                let write = graph.node(kv);
                if let Op::CacheWrite = write.op {
                    let heads = [num_kv_heads as usize, head_dim as usize];
                    cache_heads.insert(write.inputs[1], heads);
                }
            }
        }
    }

    // Norms read `bf16` weights where matrices are of fewer bits.
    let (matrices, norms) = match precision {
        Precision::Int8 => (npu::DType::Q8, npu::DType::BF16),
        Precision::Bf16 => (npu::DType::BF16, npu::DType::BF16),
        // No device of `npu` is given `f16`, see `Device::precisions`.
        Precision::F16 => (npu::DType::F16, npu::DType::F16),
        Precision::F32 => (npu::DType::F32, npu::DType::F32),
    };
    let mut lowering = Lowering {
        g: npu::Graph::new(),
        roles,
        values: vec![None; nodes.len()],
        reshapes: HashMap::new(),
        positions: HashMap::new(),
    };
    let mut bindings = HashMap::new();
    let mut missing = Vec::<String>::new();
    for node in nodes {
        if (node.inputs.iter()).any(|&i| lowering.values[i as usize].is_none()) {
            continue;
        }
        let shape = &node.ty.shape[..];
        let role = lowering.roles[node.id as usize];
        let mut parameter = |g: &mut npu::Graph, name: &str| {
            if node.ty.dtype != DType::F32 {
                return None;
            }
            let (dtype, transposed, stored) = match role {
                Some(Role::Cache) => {
                    let mut stored = shape.to_vec();
                    if let Some(&[heads, head]) = cache_heads.get(&node.id) {
                        stored = vec![shape[0], heads, head];
                    }
                    let state = g.state(name, npu::TensorType::f32(&stored));
                    let columns = shape[1];
                    let binding = Binding {
                        dtype: npu::DType::F32,
                        transposed: None,
                        columns,
                    };
                    bindings.insert(name.to_string(), binding);
                    return Some(state);
                }
                Some(Role::Transposed) => {
                    let &[rows, columns] = shape else {
                        return None;
                    };
                    (matrices, Some([rows, columns]), vec![columns, rows])
                }
                Some(Role::Matrix) => (matrices, None, shape.to_vec()),
                Some(Role::Norm) => (norms, None, shape.to_vec()),
                Some(Role::Value) | None => (npu::DType::F32, None, shape.to_vec()),
            };
            let columns = *stored.last().unwrap_or(&1);
            let binding = Binding {
                dtype,
                transposed,
                columns,
            };
            bindings.insert(name.to_string(), binding);
            Some(g.parameter(name, npu::TensorType::new(&stored, dtype)))
        };
        let value = lowering.node(graph, node, &mut parameter);
        if value.is_none() {
            let operation = format!("{:?} of {:?}", node.op, node.ty.shape);
            let operation: String = operation.chars().take(120).collect();
            if !missing.contains(&operation) {
                missing.push(operation);
            }
        }
        lowering.values[node.id as usize] = value;
    }
    if !missing.is_empty() {
        return Err(missing);
    }
    let outputs: Vec<npu::NodeId> = (graph.outputs().iter())
        .map(|&id| lowering.value(graph, id))
        .collect();
    lowering.g.set_outputs(&outputs);
    Ok(Lowered {
        graph: lowering.g,
        bindings,
    })
}
