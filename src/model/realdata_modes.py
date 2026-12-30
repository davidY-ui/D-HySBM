"""Define the seven modes used to fit and summarize both school datasets."""

# The baseline w-share uses relative affinities W and training scales s_d = d(d−1)m_d/N².
# All modes use the same BP equations. All except p-share recover p^(d) = s_d W_g.
MODE_HELP = {
    'w-share':     '各阶共享 W，保留各阶尺度。扣除自配对，联合满足归一化和上限。',
    'w-differ':    '每阶单独更新 W^(d)，其余约束与 w-share 相同。',
    'w-original':  '原稿共享 W。忽略自配对，归一化后截断，不再补偿均值。',
    'w-no-finite': '仅关闭自配对扣除，仍联合满足归一化和上限。',
    'w-soft':      '用节点后验均值更新先验，用 QᵀQ/N 扣除软分配下的自配对。',
    'w-floor':     '硬分配先验下限由 1e-20 调至 1e-4 后再归一化，检验空社团的影响。',
    'p-share':     '各阶共用完整 p，扣除自配对并限制上限，不再逐阶匹配均值。',
}
MODES = tuple(MODE_HELP)
