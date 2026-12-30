//! 全时间快照的空间 BP 阶段：时间证据固定，各快照独立更新，返回后统一更新时间链。
//! 复用原超边内核，不改变亲和矩阵、活动模型或超边消息方程。

use ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2,
            PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use super::{process_one_hye_loop_p_data, temporal_logsumexp};

/// 输入一列对数权重，原地输出与 Python normalized_log 一致的归一化消息。
/// 公式：x'=max(x-LSE(x),-30)，输出 x'-log(sum(exp(x')))；全零权重报错。
fn normalize_spatial(values: &mut [f64]) -> Result<(), String> {
    let norm = temporal_logsumexp(values);
    if !norm.is_finite() || values.iter().any(|v| v.is_nan() || *v == f64::INFINITY) {
        return Err("Impossible observation: all community weights are zero or nonfinite".into());
    }
    for value in values.iter_mut() {
        *value = (*value - norm).max(-30.0);
    }
    let renorm = values.iter().map(|v| v.exp()).sum::<f64>().ln();
    for value in values.iter_mut() {
        *value -= renorm;
    }
    Ok(())
}

/// 输入旧/候选对数概率与阻尼系数，输出概率混合后的对数。
/// 公式：log(gamma*exp(old)+(1-gamma)*exp(candidate))；gamma=0 直接返回候选。
fn damp_log(old: f64, candidate: f64, damping: f64) -> f64 {
    if damping == 0.0 {
        return candidate;
    }
    let x = damping.ln() + old;
    let y = (-damping).ln_1p() + candidate;
    x.max(y) + (-(x - y).abs()).exp().ln_1p()
}

/// 一个快照的只读视图；所有切片的 Python 借用守卫在并行区域之外保持存活。
struct Snapshot<'a> {
    indptr: &'a [i64],
    indices: &'a [i64],
    old_u: &'a [f64],
    old_hat_u: &'a [f64],
    total: &'a [f64],
    node_mask: &'a [bool],
    factor_mask: &'a [bool],
}

/// 输入一个快照和共享亲和参数，输出两个 (K,nnz) 平铺矩阵及未阻尼最大残差。
/// u*=N(total_i-old_hat_u)，再阻尼/掩码；hat_u*=N(原超边内核(u_new))，再阻尼/掩码。
/// 即使掩码为 false，也计算候选与残差，保持原有收敛判据。
fn update_snapshot(
    snapshot: &Snapshot<'_>, p: &[f64], orders: &[i64], k: usize, damping: f64,
) -> Result<(Vec<f64>, Vec<f64>, f64), String> {
    let nnz = snapshot.indices.len();
    let mut new_u = snapshot.old_u.to_vec();
    let mut new_hat_u = snapshot.old_hat_u.to_vec();
    let mut residual: f64 = 0.0;
    let mut candidate = vec![0.0; k];
    for pos in 0..nnz {
        let node = snapshot.indices[pos] as usize;
        for a in 0..k {
            candidate[a] = snapshot.total[node * k + a] - snapshot.old_hat_u[a * nnz + pos];
        }
        normalize_spatial(&mut candidate)?;
        for a in 0..k {
            let offset = a * nnz + pos;
            residual = residual.max((candidate[a] - snapshot.old_u[offset]).abs());
            if snapshot.node_mask[pos] {
                new_u[offset] = damp_log(snapshot.old_u[offset], candidate[a], damping);
            }
        }
    }

    // 与外层快照并行共用一个 Rayon 池；不为每个快照另开线程池。
    let factors: Vec<_> = (0..snapshot.indptr.len() - 1).into_par_iter().map(|edge| {
        // mask=None：所有超边候选参与残差，dropout 只决定最后的写回。
        let mut part = process_one_hye_loop_p_data(edge as i64, snapshot.indptr, &new_u,
            nnz, p, orders.len(), orders, k, None)?;
        let mut factor_residual: f64 = 0.0;
        for (position, values) in part.positions.iter().zip(part.psi_vals.chunks_exact_mut(k)) {
            let pos = *position as usize;
            normalize_spatial(values)?;
            for a in 0..k {
                let previous = snapshot.old_hat_u[a * nnz + pos];
                factor_residual = factor_residual.max((values[a] - previous).abs());
                values[a] = if snapshot.factor_mask[pos] {
                    damp_log(previous, values[a], damping)
                } else { previous };
            }
        }
        Ok::<_, String>((part, factor_residual))
    }).collect();
    for result in factors {
        let (part, factor_residual) = result?;
        residual = residual.max(factor_residual);
        for (position, values) in part.positions.iter().zip(part.psi_vals.chunks_exact(k)) {
            let pos = *position as usize;
            for a in 0..k {
                new_hat_u[a * nnz + pos] = values[a];
            }
        }
    }
    Ok((new_u, new_hat_u, residual))
}

/// 输入全部 T 个快照的 CSC、旧消息及固定时间证据，返回全部新空间消息和最大残差。
///
/// indptrs/indices: T 个 int64 向量；old_u/old_hat_u: T 个 (K,nnz_t) float64 矩阵。
/// total=L+f+g: (T,N,K) float64；p_layers: (阶数数,K,K)；orders: int64 阶数向量。
/// node_masks/factor_masks: T 个长度 nnz_t 的 bool 向量，true 表示更新；由 Python 预先抽样。
/// damping 属于 [0,1)。所有数组须为 C-contiguous；函数不修改任何输入。
///
/// 计算公式：u_it→e(a)∝f_it(a)g_it(a)e^{-h_it(a)}∏_{f≠e}hat_u_f→it(a)，
/// hat_u 使用已有 process_one_hye_loop_p_data；归一化、阻尼及残差见上述函数。
/// 释放 GIL 后按快照/超边并行；全部完成后返回，调用方随后运行时间链更新。
#[pyfunction]
pub(crate) fn compute_spatial_snapshots<'py>(
    py: Python<'py>,
    indptrs: Vec<PyReadonlyArray1<'py, i64>>,
    indices: Vec<PyReadonlyArray1<'py, i64>>,
    old_u: Vec<PyReadonlyArray2<'py, f64>>,
    old_hat_u: Vec<PyReadonlyArray2<'py, f64>>,
    total: PyReadonlyArray3<'py, f64>,
    p_layers: PyReadonlyArray3<'py, f64>,
    orders: PyReadonlyArray1<'py, i64>,
    node_masks: Vec<PyReadonlyArray1<'py, bool>>,
    factor_masks: Vec<PyReadonlyArray1<'py, bool>>,
    damping: f64,
) -> PyResult<(Vec<Bound<'py, PyArray2<f64>>>, Vec<Bound<'py, PyArray2<f64>>>, f64)> {
    let shape = total.shape();
    let (t, n, k) = (shape[0], shape[1], shape[2]);
    if t == 0 || n == 0 || k == 0 || !damping.is_finite() || !(0.0..1.0).contains(&damping) {
        return Err(PyValueError::new_err("Require positive (T,N,K) and damping in [0,1)"));
    }
    if [indptrs.len(), indices.len(), old_u.len(), old_hat_u.len(), node_masks.len(), factor_masks.len()]
        .iter().any(|&len| len != t) {
        return Err(PyValueError::new_err("Supply exactly T CSC/message/mask arrays"));
    }
    if !total.is_c_contiguous() || !p_layers.is_c_contiguous() || !orders.is_c_contiguous() {
        return Err(PyValueError::new_err("total, p_layers and orders must be C-contiguous"));
    }
    let total_data = total.as_slice()?;
    let p = p_layers.as_slice()?;
    let selected = orders.as_slice()?;
    if selected.is_empty() || p_layers.shape() != [selected.len(), k, k]
        || selected.iter().any(|&d| d < 2 || d as usize > n)
        || selected.iter().enumerate().any(|(i, d)| selected[..i].contains(d)) {
        return Err(PyValueError::new_err("Require distinct orders in [2,N] and p_layers shape (D,K,K)"));
    }
    if total_data.iter().any(|v| v.is_nan() || *v == f64::INFINITY)
        || p.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(PyValueError::new_err("total must not contain NaN/+inf; affinities must be finite and nonnegative"));
    }
    let mut snapshots = Vec::with_capacity(t);
    for time in 0..t {
        if !indptrs[time].is_c_contiguous() || !indices[time].is_c_contiguous()
            || !old_u[time].is_c_contiguous() || !old_hat_u[time].is_c_contiguous()
            || !node_masks[time].is_c_contiguous() || !factor_masks[time].is_c_contiguous() {
            return Err(PyValueError::new_err("CSC, messages and masks must be C-contiguous"));
        }
        let ptr = indptrs[time].as_slice()?;
        let nodes = indices[time].as_slice()?;
        let nnz = nodes.len();
        if old_u[time].shape() != [k, nnz] || old_hat_u[time].shape() != [k, nnz]
            || node_masks[time].len() != nnz || factor_masks[time].len() != nnz {
            return Err(PyValueError::new_err("Messages require shape (K,nnz); masks require length nnz"));
        }
        if ptr.first() != Some(&0) || ptr.last().copied() != Some(nnz as i64)
            || ptr.windows(2).any(|pair| pair[1] < pair[0] || !selected.contains(&(pair[1] - pair[0])))
            || nodes.iter().any(|&node| node < 0 || node as usize >= n) {
            return Err(PyValueError::new_err("Invalid CSC: indptr/ranges/order or node index outside [0,N)"));
        }
        let u = old_u[time].as_slice()?;
        let hat_u = old_hat_u[time].as_slice()?;
        if u.iter().chain(hat_u.iter()).any(|v| !v.is_finite()) {
            return Err(PyValueError::new_err("Old spatial log messages must be finite (normalized and floored)"));
        }
        snapshots.push(Snapshot { indptr: ptr, indices: nodes, old_u: u, old_hat_u: hat_u,
            total: &total_data[time * n * k..(time + 1) * n * k],
            node_mask: node_masks[time].as_slice()?, factor_mask: factor_masks[time].as_slice()? });
    }
    // 只捕获普通只读切片；任何 Python 数组对象均不在并行工作线程中操作。
    let results: Vec<_> = py.detach(|| snapshots.par_iter()
        .map(|snapshot| update_snapshot(snapshot, p, selected, k, damping)).collect());
    let mut node_outputs = Vec::with_capacity(t);
    let mut factor_outputs = Vec::with_capacity(t);
    let mut residual: f64 = 0.0;
    for (snapshot, result) in snapshots.iter().zip(results) {
        let (u, hat_u, delta) = result.map_err(PyValueError::new_err)?;
        let shape = (k, snapshot.indices.len());
        node_outputs.push(Array2::from_shape_vec(shape, u)
            .map_err(|error| PyValueError::new_err(error.to_string()))?.into_pyarray(py));
        factor_outputs.push(Array2::from_shape_vec(shape, hat_u)
            .map_err(|error| PyValueError::new_err(error.to_string()))?.into_pyarray(py));
        residual = residual.max(delta);
    }
    Ok((node_outputs, factor_outputs, residual))
}
