import math
import random
import time
from dataclasses import dataclass
from multiprocessing import Pool, cpu_count, get_context
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import rqdatac
try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None


# ==============================
# 参数区
# ==============================
INDEX_ID = "000852.XSHG"  # 中证1000指数
START_DATE = "2022-01-01"
END_DATE = "2026-04-16"
RSI_PERIOD = 6  # 按你的要求固定为 6

POP_SIZE = 80
GENERATIONS = 50
TOURNAMENT_K = 4
CROSSOVER_RATE = 0.85
MUTATION_RATE = 0.25
ELITE_NUM = 4
USE_MULTIPROCESS = True

# 可接受的最大回撤上限（越小越严格）
MAX_DRAWDOWN_LIMIT = 0.22

# 适应度权重：IC 为主，分类能力为辅，回撤为约束处罚
W_IC = 0.75
W_ACC = 0.25
W_DD_PENALTY = 0.60

# 归一化区间（可根据经验微调）
IC_MIN, IC_MAX = -0.05, 0.05
ACC_MIN, ACC_MAX = 0.45, 0.65
MDD_MIN, MDD_MAX = 0.00, 0.35
RET_MIN, RET_MAX = -0.20, 0.40

# 可交易性约束
MIN_LONG_RATIO = 0.10
MAX_LONG_RATIO = 0.80
MIN_SWITCHES = 12
MIN_SWITCH_RATE = 0.02  # 至少发生 2% 的状态切换（按样本数动态计算）
MAX_SWITCH_RATE = 0.12  # 切换过于频繁会造成噪声交易
W_SWITCH_COST = 0.45    # 频繁切换惩罚强度
W_SWITCH_LINEAR = 0.12  # 按换手率持续惩罚（不只惩罚超阈值）
THRESHOLD_BIAS = -0.01  # 轻微下调阈值，缓解系统性偏空
USE_QUANTILE_TRIGGER = False
TARGET_LONG_RATIO = 0.30  # 软引导目标持仓占比
QUANTILE_WINDOW = 120
W_LONG_RATIO_SOFT = 0.20
LONG_RATIO_SOFT_BAND = 0.12
USE_ADAPTIVE_THRESHOLD = False
THR_ADAPT_WINDOW = 80
THR_ADAPT_GAIN = 0.10
THR_ADAPT_MAX_SHIFT = 0.03

# 训练/验证划分（按时间顺序 7:3）
TRAIN_RATIO = 0.70

# WFA 自适应窗口
WFA_MIN_WINDOW = 30
WFA_MAX_WINDOW = 120
WFA_STEP_RATIO = 0.33

# 因子有效性验收阈值
PASS_IC = 0.03
PASS_IR = 0.50
PASS_SHARPE = 1.50
PASS_MAX_DD = 0.20
PASS_WFA_SHARPE_OBS = 0.80
PASS_WFA_NEG_RATIO_OBS = 0.40
PASS_IR_STD = 0.00
PASS_SHARPE_STD = 1.40
PASS_WFA_PASS_RATIO_STD = 0.60
PASS_GEN_GAP_STD = 0.06
ENABLE_DIRECTION_AB_TEST = True
USE_FIXED_PARAMS_MODE = False
FIXED_SCORE_SIGN = -1.0  # -1 代表反向，+1 代表正向
FIXED_PARAMS = {
    "rsi_low": 35.72,
    "rsi_high": 86.07,
    "w_rsi": 1.9902,
    "mom_window": 13,
    "ma_window": 40,
    "w_mom": -0.0683,
    "w_ma": 0.7460,
    "bias": 0.3628,
    "pred_threshold": 0.5058,
}

# 权重正则：抑制过大负权重与整体权重幅度（减轻过拟合）
W_NEG_WEIGHT_REG = 0.55  # 对 max(0,-w)^2 惩罚

# 训练期滚动 IC 稳定性（近似 WFA：惩罚“均值偏负 / 波动过大”）
ROLL_IC_WINDOW = 60
ROLL_IC_MIN_PERIODS = 40
W_ROLL_IC_STAB = 0.35

# 训练尾部伪样本外：迫使 GA 不要只在全训练期刷 IC
INNER_VALID_TAIL = 0.35
INNER_VALID_MIN_ROWS = 50
W_INNER_IC_PENALTY = 0.45


def log_progress(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


@dataclass
class Individual:
    # 基础因子规则参数（你给定的 RSI 逻辑）
    rsi_high: float  # RSI > rsi_high 时更偏向下跌
    rsi_low: float   # RSI < rsi_low 时更偏向上涨
    w_rsi: float
    # 其他辅助因子（自行决定）
    mom_window: int
    ma_window: int
    w_mom: float
    w_ma: float
    bias: float
    pred_threshold: float

    fitness: float = -1e9
    ic: float = np.nan
    acc: float = np.nan
    max_drawdown: float = np.nan
    long_ratio: float = np.nan
    switches: float = np.nan

    def clone(self) -> "Individual":
        return Individual(**self.__dict__)


def minmax_norm(x: float, xmin: float, xmax: float) -> float:
    if math.isnan(x):
        return 0.0
    if xmax <= xmin:
        return 0.0
    v = (x - xmin) / (xmax - xmin)
    return float(np.clip(v, 0.0, 1.0))


def calc_rsi(close: pd.Series, period: int = 6) -> pd.Series:
    diff = close.diff()
    up = diff.clip(lower=0.0)
    down = (-diff).clip(lower=0.0)
    avg_up = up.ewm(alpha=1 / period, adjust=False).mean()
    avg_down = down.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_up / (avg_down.replace(0, np.nan))
    rsi = 100 - 100 / (1 + rs)
    return rsi.fillna(50.0)


def sigmoid(x: pd.Series) -> pd.Series:
    return 1.0 / (1.0 + np.exp(-x.clip(-20, 20)))


def robust_zscore_clip(series: pd.Series, lower_q: float = 0.01, upper_q: float = 0.99) -> pd.Series:
    """先分位数截尾，再做标准化，避免极端值把 score 压扁。"""
    s = series.copy()
    lo = s.quantile(lower_q)
    hi = s.quantile(upper_q)
    s = s.clip(lower=lo, upper=hi)
    mu = s.mean()
    sd = s.std()
    if pd.isna(sd) or sd < 1e-12:
        return pd.Series(0.0, index=s.index)
    z = (s - mu) / sd
    return z.clip(-3.0, 3.0)


def apply_prediction_rule(out: pd.DataFrame, ind: "Individual") -> pd.DataFrame:
    """统一预测触发规则：基础阈值 + 可选滚动分位数触发（避免未来信息）。"""
    base_thr = float(np.clip(ind.pred_threshold + THRESHOLD_BIAS, 0.40, 0.60))
    if USE_QUANTILE_TRIGGER:
        q_level = float(np.clip(1.0 - TARGET_LONG_RATIO, 0.05, 0.95))
        minp = max(20, QUANTILE_WINDOW // 3)
        rolling_q = (
            out["prob_up"]
            .rolling(QUANTILE_WINDOW, min_periods=minp)
            .quantile(q_level)
            .shift(1)
        )
        out["trigger_thr"] = rolling_q.fillna(base_thr)
        out["pred"] = (out["prob_up"] >= out["trigger_thr"]).astype(int)
    else:
        if USE_ADAPTIVE_THRESHOLD:
            # 基于过去窗口持仓率对阈值做小幅校正：不改因子分数，仅优化交易映射
            base_pred = (out["prob_up"] >= base_thr).astype(int)
            minp = max(20, THR_ADAPT_WINDOW // 3)
            rolling_long = (
                base_pred.shift(1).rolling(THR_ADAPT_WINDOW, min_periods=minp).mean()
            )
            dev = (TARGET_LONG_RATIO - rolling_long).fillna(0.0)
            shift = (THR_ADAPT_GAIN * dev).clip(-THR_ADAPT_MAX_SHIFT, THR_ADAPT_MAX_SHIFT)
            trigger_thr = (base_thr - shift).clip(0.40, 0.60)
            out["trigger_thr"] = trigger_thr
            out["pred"] = (out["prob_up"] >= out["trigger_thr"]).astype(int)
        else:
            out["trigger_thr"] = base_thr
            out["pred"] = (out["prob_up"] >= base_thr).astype(int)
    return out


def max_drawdown(equity: pd.Series) -> float:
    cummax = equity.cummax()
    dd = 1 - equity / cummax
    return float(dd.max())


def in_notebook() -> bool:
    try:
        from IPython import get_ipython

        shell = get_ipython()
        if shell is None:
            return False
        return shell.__class__.__name__ in ("ZMQInteractiveShell", "TerminalInteractiveShell")
    except Exception:
        return False


def fetch_index_data() -> pd.DataFrame:
    # 米筐 get_price 常见返回 MultiIndex，这里显式处理
    t0 = time.perf_counter()
    log_progress("开始拉取中证1000日线数据...")
    raw = rqdatac.get_price(
        order_book_ids=INDEX_ID,
        start_date=START_DATE,
        end_date=END_DATE,
        frequency="1d",
        fields=["open", "high", "low", "close", "volume"],
        adjust_type="none",
        expect_df=True,
    )

    if isinstance(raw.index, pd.MultiIndex):
        # 常见索引: ['order_book_id', 'date']
        df = raw.xs(INDEX_ID, level=0).copy()
    else:
        df = raw.copy()

    df = df.sort_index()
    df["ret1"] = df["close"].pct_change()
    df["next_ret"] = df["ret1"].shift(-1)
    df["y"] = (df["next_ret"] > 0).astype(int)
    log_progress(f"数据拉取完成，耗时 {time.perf_counter() - t0:.2f}s")
    return df


def build_features(df: pd.DataFrame, ind: Individual) -> pd.DataFrame:
    out = df.copy()
    out["rsi6"] = calc_rsi(out["close"], RSI_PERIOD)
    out["mom"] = out["close"].pct_change(ind.mom_window)
    out["ma"] = out["close"].rolling(ind.ma_window).mean()
    out["ma_gap"] = out["close"] / out["ma"] - 1.0
    out["mom_r"] = robust_zscore_clip(out["mom"].fillna(0.0))
    out["ma_gap_r"] = robust_zscore_clip(out["ma_gap"].fillna(0.0))

    # 基础规则：RSI 高位偏空，低位偏多
    rsi_signal = np.where(
        out["rsi6"] > ind.rsi_high,
        -1.0,
        np.where(out["rsi6"] < ind.rsi_low, 1.0, 0.0),
    )
    out["rsi_signal"] = rsi_signal
    out["score_raw"] = (
        ind.bias
        + ind.w_rsi * out["rsi_signal"]
        + ind.w_mom * out["mom_r"]
        + ind.w_ma * out["ma_gap_r"]
    )
    out["prob_up"] = sigmoid(out["score_raw"])
    out = apply_prediction_rule(out, ind)
    return out


_GLOBAL_DF: pd.DataFrame = pd.DataFrame()
_GLOBAL_SCORE_SIGN = 1.0


def _init_worker(df: pd.DataFrame, score_sign: float = 1.0) -> None:
    global _GLOBAL_DF
    global _GLOBAL_SCORE_SIGN
    _GLOBAL_DF = df
    _GLOBAL_SCORE_SIGN = float(score_sign)


def evaluate_individual(ind: Individual) -> Individual:
    df = _GLOBAL_DF
    work = build_features(df, ind)
    # P1: 方向测试，score_sign=-1 等价于测试标签反向/因子反向
    if _GLOBAL_SCORE_SIGN < 0:
        work["score_raw"] = -work["score_raw"]
        work["prob_up"] = sigmoid(work["score_raw"])
        work = apply_prediction_rule(work, ind)
    work = work.dropna(subset=["next_ret", "prob_up", "y"])

    if len(work) < 80:
        ind.fitness = -1e6
        return ind

    # 目标1：IC（以连续 next_ret 与评分 score_raw 的相关系数）
    ic = work["score_raw"].corr(work["next_ret"], method="pearson")
    if pd.isna(ic):
        ic = -1.0

    # 目标2：分类准确率（次日涨跌）
    acc = float((work["pred"] == work["y"]).mean())

    # 构建策略净值（分类为涨则持有指数，否则空仓）
    strategy_ret = np.where(work["pred"] == 1, work["next_ret"], 0.0)
    equity = pd.Series(1 + strategy_ret, index=work.index).cumprod()
    mdd = max_drawdown(equity)
    ann_ret = equity.iloc[-1] ** (252 / len(equity)) - 1
    long_ratio = float(work["pred"].mean())
    switches = int((work["pred"].diff().abs().fillna(0) > 0).sum())

    ic_n = minmax_norm(ic, IC_MIN, IC_MAX)
    acc_n = minmax_norm(acc, ACC_MIN, ACC_MAX)
    mdd_n = minmax_norm(mdd, MDD_MIN, MDD_MAX)
    ret_n = minmax_norm(float(ann_ret), RET_MIN, RET_MAX)

    # 最大回撤硬约束 + 软惩罚
    hard_penalty = 0.0
    if mdd > MAX_DRAWDOWN_LIMIT:
        hard_penalty = 0.35 + (mdd - MAX_DRAWDOWN_LIMIT) * 2.0

    # 可交易性约束：避免“全程空仓”这类假优解
    if long_ratio < MIN_LONG_RATIO:
        hard_penalty += 0.30 + (MIN_LONG_RATIO - long_ratio) * 4.0
    if long_ratio > MAX_LONG_RATIO:
        hard_penalty += 0.20 + (long_ratio - MAX_LONG_RATIO) * 2.0
    # 软约束：轻微引导 long_ratio 向目标区间靠拢，避免分位数硬触发破坏 IC
    soft_dev = max(0.0, abs(long_ratio - TARGET_LONG_RATIO) - LONG_RATIO_SOFT_BAND)
    hard_penalty += W_LONG_RATIO_SOFT * soft_dev
    min_switches_required = max(MIN_SWITCHES, int(len(work) * MIN_SWITCH_RATE))
    if switches < min_switches_required:
        hard_penalty += 0.20 + (min_switches_required - switches) / max(min_switches_required, 1) * 0.50
    # 切换率惩罚：先按换手率持续惩罚，再对超阈值部分加重惩罚
    switch_rate = switches / max(len(work), 1)
    hard_penalty += W_SWITCH_LINEAR * switch_rate
    if switch_rate > MAX_SWITCH_RATE:
        hard_penalty += W_SWITCH_COST * (switch_rate - MAX_SWITCH_RATE)

    # 训练集时间尾部伪样本外 IC：缓解“全样本 IC 高、真验证 IC≈0”
    split_i = int(len(work) * (1.0 - INNER_VALID_TAIL))
    if len(work) - split_i >= INNER_VALID_MIN_ROWS:
        tail = work.iloc[split_i:]
        ic_tail = tail["score_raw"].corr(tail["next_ret"], method="pearson")
        if pd.notna(ic_tail) and ic_tail < 0.02:
            hard_penalty += W_INNER_IC_PENALTY * float(0.02 - ic_tail)

    # 负权重正则：限制 w_mom / w_ma 大幅为负（w_rsi 通常为正，单独惩罚负侧）
    neg_w = max(0.0, -float(ind.w_mom)) ** 2 + max(0.0, -float(ind.w_ma)) ** 2 + max(0.0, -float(ind.w_rsi)) ** 2
    neg_penalty = W_NEG_WEIGHT_REG * neg_w

    # 滚动 IC 稳定性：与样本外 WFA 负均值问题同向约束
    roll_ic = (
        work["score_raw"]
        .rolling(ROLL_IC_WINDOW, min_periods=ROLL_IC_MIN_PERIODS)
        .corr(work["next_ret"])
        .dropna()
    )
    if len(roll_ic) >= 5:
        ric_mean = float(roll_ic.mean())
        ric_std = float(roll_ic.std())
        stab_penalty = W_ROLL_IC_STAB * (
            max(0.0, -ric_mean) + 0.5 * ric_std
        )
    else:
        stab_penalty = 0.0

    fitness = (
        W_IC * ic_n
        + W_ACC * acc_n
        + 0.05 * ret_n
        - W_DD_PENALTY * mdd_n
        - hard_penalty
        - neg_penalty
        - stab_penalty
    )

    ind.ic = float(ic)
    ind.acc = float(acc)
    ind.max_drawdown = float(mdd)
    ind.long_ratio = float(long_ratio)
    ind.switches = float(switches)
    ind.fitness = float(fitness)
    return ind


def random_individual() -> Individual:
    rsi_low = random.uniform(15, 32)
    rsi_high = random.uniform(72, 92)
    if rsi_low >= rsi_high - 15:
        rsi_low = min(rsi_low, rsi_high - 15)

    return Individual(
        rsi_high=rsi_high,
        rsi_low=rsi_low,
        w_rsi=random.uniform(0.5, 2.5),
        mom_window=random.randint(5, 20),
        ma_window=random.randint(10, 30),
        w_mom=random.uniform(-1.5, 1.5),
        w_ma=random.uniform(0.0, 1.5),
        bias=random.uniform(-0.8, 0.8),
        pred_threshold=random.uniform(0.47, 0.52),
    )


def tournament_selection(population: List[Individual], k: int = TOURNAMENT_K) -> Individual:
    candidates = random.sample(population, k)
    candidates.sort(key=lambda x: x.fitness, reverse=True)
    return candidates[0].clone()


def crossover(p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
    c1, c2 = p1.clone(), p2.clone()
    if random.random() > CROSSOVER_RATE:
        return c1, c2

    alpha = random.uniform(0.2, 0.8)
    for key in ["rsi_high", "rsi_low", "w_rsi", "w_mom", "w_ma", "bias", "pred_threshold"]:
        v1, v2 = getattr(c1, key), getattr(c2, key)
        setattr(c1, key, alpha * v1 + (1 - alpha) * v2)
        setattr(c2, key, alpha * v2 + (1 - alpha) * v1)

    if random.random() < 0.5:
        c1.mom_window, c2.mom_window = c2.mom_window, c1.mom_window
    if random.random() < 0.5:
        c1.ma_window, c2.ma_window = c2.ma_window, c1.ma_window

    repair_individual(c1)
    repair_individual(c2)
    return c1, c2


def mutate(ind: Individual) -> None:
    if random.random() < MUTATION_RATE:
        ind.rsi_low += random.gauss(0, 2.5)
    if random.random() < MUTATION_RATE:
        ind.rsi_high += random.gauss(0, 2.5)
    if random.random() < MUTATION_RATE:
        ind.w_rsi += random.gauss(0, 0.25)
    if random.random() < MUTATION_RATE:
        ind.w_mom += random.gauss(0, 0.30)
    if random.random() < MUTATION_RATE:
        ind.w_ma += random.gauss(0, 0.30)
    if random.random() < MUTATION_RATE:
        ind.bias += random.gauss(0, 0.20)
    if random.random() < MUTATION_RATE:
        ind.pred_threshold += random.gauss(0, 0.01)
    if random.random() < MUTATION_RATE:
        ind.mom_window += random.randint(-2, 2)
    if random.random() < MUTATION_RATE:
        ind.ma_window += random.randint(-3, 3)
    repair_individual(ind)


def repair_individual(ind: Individual) -> None:
    ind.rsi_low = float(np.clip(ind.rsi_low, 10, 45))
    ind.rsi_high = float(np.clip(ind.rsi_high, 60, 92))
    if ind.rsi_low >= ind.rsi_high - 10:
        mid = (ind.rsi_low + ind.rsi_high) / 2
        ind.rsi_low = mid - 6
        ind.rsi_high = mid + 6
    ind.w_rsi = float(np.clip(ind.w_rsi, 0.35, 4.0))
    ind.w_mom = float(np.clip(ind.w_mom, -1.8, 1.8))
    ind.w_ma = float(np.clip(ind.w_ma, 0.0, 1.8))
    ind.bias = float(np.clip(ind.bias, -1.2, 1.2))
    ind.pred_threshold = float(np.clip(ind.pred_threshold, 0.46, 0.53))
    ind.mom_window = int(np.clip(ind.mom_window, 5, 30))
    ind.ma_window = int(np.clip(ind.ma_window, 10, 60))


def evaluate_population(population: List[Individual], df: pd.DataFrame, n_jobs: int, score_sign: float = 1.0) -> List[Individual]:
    # 在米筐/研究环境中，先初始化 rqdatac 再 fork 容易卡住，这里强制使用 spawn
    # 同时通过 initializer 只向子进程传一次 df，避免每个个体重复序列化 df。
    if n_jobs <= 1:
        _init_worker(df, score_sign=score_sign)
        return [evaluate_individual(ind) for ind in population]

    ctx = get_context("spawn")
    with ctx.Pool(
        processes=n_jobs,
        initializer=_init_worker,
        initargs=(df, score_sign),
    ) as pool:
        evaluated = pool.map(evaluate_individual, population)
    return evaluated


def run_ga(df: pd.DataFrame, seed: int = 42, score_sign: float = 1.0) -> Individual:
    ga_t0 = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)

    if (not USE_MULTIPROCESS) or in_notebook():
        n_jobs = 1
    else:
        n_jobs = max(1, cpu_count() - 1)
    log_progress(f"遗传算法启动，使用进程数: {n_jobs}，方向: {'正向' if score_sign > 0 else '反向'}")

    population = [random_individual() for _ in range(POP_SIZE)]
    log_progress(f"初始化种群完成，个体数: {len(population)}")
    population = evaluate_population(population, df, n_jobs=n_jobs, score_sign=score_sign)
    population.sort(key=lambda x: x.fitness, reverse=True)

    best = population[0].clone()

    if tqdm is not None:
        pbar = tqdm(total=GENERATIONS, desc="GA优化进度", ncols=120)
    else:
        pbar = None

    for g in range(1, GENERATIONS + 1):
        population.sort(key=lambda x: x.fitness, reverse=True)
        elites = [population[i].clone() for i in range(ELITE_NUM)]
        new_pop: List[Individual] = elites[:]

        while len(new_pop) < POP_SIZE:
            p1 = tournament_selection(population)
            p2 = tournament_selection(population)
            c1, c2 = crossover(p1, p2)
            mutate(c1)
            mutate(c2)
            new_pop.append(c1)
            if len(new_pop) < POP_SIZE:
                new_pop.append(c2)

        population = evaluate_population(new_pop, df, n_jobs=n_jobs, score_sign=score_sign)
        population.sort(key=lambda x: x.fitness, reverse=True)

        if population[0].fitness > best.fitness:
            best = population[0].clone()

        elapsed = time.perf_counter() - ga_t0
        if pbar is not None:
            pbar.set_postfix(
                fitness=f"{population[0].fitness:.4f}",
                ic=f"{population[0].ic:.4f}",
                acc=f"{population[0].acc:.4f}",
                mdd=f"{population[0].max_drawdown:.4f}",
                t=f"{elapsed:.1f}s",
            )
            pbar.update(1)
        elif (g == 1) or (g % 5 == 0) or (g == GENERATIONS):
            # 没有 tqdm 时，降级为低频日志，避免刷屏
            log_progress(
                f"Gen {g:02d}/{GENERATIONS} | "
                f"fitness={population[0].fitness:.4f}, "
                f"IC={population[0].ic:.4f}, "
                f"ACC={population[0].acc:.4f}, "
                f"MDD={population[0].max_drawdown:.4f}, "
                f"耗时={elapsed:.1f}s"
            )

    if pbar is not None:
        pbar.close()
    log_progress(f"遗传算法结束，总耗时 {time.perf_counter() - ga_t0:.2f}s")
    return best


def _ir_from_series(ic_series: pd.Series) -> float:
    if len(ic_series) < 2:
        return 0.0
    mu = float(ic_series.mean())
    sd = float(ic_series.std())
    return 0.0 if sd < 1e-12 else mu / sd


def backtest_with_individual(df: pd.DataFrame, ind: Individual, score_sign: float = 1.0) -> Dict[str, float]:
    work = build_features(df, ind).dropna(subset=["next_ret", "prob_up", "y"])
    if score_sign < 0:
        work["score_raw"] = -work["score_raw"]
        work["prob_up"] = sigmoid(work["score_raw"])
        work = apply_prediction_rule(work, ind)
    strategy_ret = np.where(work["pred"] == 1, work["next_ret"], 0.0)
    equity = pd.Series(1 + strategy_ret, index=work.index).cumprod()

    ann_return = equity.iloc[-1] ** (252 / len(equity)) - 1
    ann_vol = pd.Series(strategy_ret).std() * np.sqrt(252)
    sharpe = ann_return / ann_vol if ann_vol > 1e-12 else 0.0
    mdd = max_drawdown(equity)
    acc = float((work["pred"] == work["y"]).mean())
    ic = float(work["score_raw"].corr(work["next_ret"]))
    long_ratio = float(work["pred"].mean())
    switches = int((work["pred"].diff().abs().fillna(0) > 0).sum())

    return {
        "annual_return": float(ann_return),
        "annual_vol": float(ann_vol),
        "sharpe": float(sharpe),
        "max_drawdown": float(mdd),
        "accuracy": float(acc),
        "ic": float(ic),
        "ir": float(_ir_from_series(work["score_raw"].rolling(20).corr(work["next_ret"]).dropna())),
        "long_ratio": float(long_ratio),
        "switches": float(switches),
        "sample_size": float(len(work)),
    }


def signal_text_report(df: pd.DataFrame, ind: Individual, label: str, recent_n: int = 8, score_sign: float = 1.0) -> None:
    work = build_features(df, ind).dropna(subset=["next_ret", "prob_up", "y"])
    if score_sign < 0:
        work["score_raw"] = -work["score_raw"]
        work["prob_up"] = sigmoid(work["score_raw"])
        work = apply_prediction_rule(work, ind)
    if len(work) == 0:
        log_progress(f"{label} 信号报告: 无可用样本")
        return

    hit_rate = float((work["pred"] == work["y"]).mean())
    long_ratio = float(work["pred"].mean())
    base_up_ratio = float(work["y"].mean())
    avg_prob = float(work["prob_up"].mean())
    avg_score = float(work["score_raw"].mean())
    switches = int((work["pred"].diff().abs().fillna(0) > 0).sum())

    log_progress(f"===== {label} 信号文字报告 =====")
    print(f"{'sample_size':>14}: {len(work)}")
    print(f"{'hit_rate':>14}: {hit_rate:.4f}")
    print(f"{'long_ratio':>14}: {long_ratio:.4f}")
    print(f"{'base_up_ratio':>14}: {base_up_ratio:.4f}")
    print(f"{'avg_prob_up':>14}: {avg_prob:.4f}")
    print(f"{'avg_score':>14}: {avg_score:.6f}")
    print(f"{'switches':>14}: {switches}")
    print("最近信号(日期 | score | prob | pred | next_ret | y):")
    tail = work[["score_raw", "prob_up", "pred", "next_ret", "y"]].tail(recent_n)
    for idx, row in tail.iterrows():
        dt = pd.to_datetime(idx).date()
        print(
            f"{dt} | "
            f"{row['score_raw']:+.4f} | "
            f"{row['prob_up']:.3f} | "
            f"{int(row['pred'])} | "
            f"{row['next_ret']:+.4%} | "
            f"{int(row['y'])}"
        )


def split_train_valid(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = df.sort_index()
    split_idx = int(len(df) * TRAIN_RATIO)
    split_idx = int(np.clip(split_idx, 1, len(df) - 1))
    train = df.iloc[:split_idx].copy()
    valid = df.iloc[split_idx:].copy()
    return train, valid


def walk_forward_validate(df: pd.DataFrame, ind: Individual, score_sign: float = 1.0) -> Dict[str, float]:
    work = build_features(df, ind).dropna(subset=["next_ret", "prob_up", "y"])
    if score_sign < 0:
        work["score_raw"] = -work["score_raw"]
        work["prob_up"] = sigmoid(work["score_raw"])
        work = apply_prediction_rule(work, ind)
    if len(work) < WFA_MIN_WINDOW:
        return {
            "wfa_pass_ratio": 0.0,
            "wfa_ic_mean": np.nan,
            "wfa_ic_std": np.nan,
            "wfa_ic_neg_ratio": np.nan,
            "wfa_sharpe_mean": np.nan,
            "wfa_windows": 0.0,
        }

    dates = pd.Index(sorted(work.index.unique()))
    window = int(np.clip(len(dates) * 0.5, WFA_MIN_WINDOW, WFA_MAX_WINDOW))
    step = max(10, int(window * WFA_STEP_RATIO))
    ic_list: List[float] = []
    sharpe_list: List[float] = []
    pass_count = 0
    total = 0
    for start in range(0, max(len(dates) - window + 1, 1), step):
        end = start + window
        if end > len(dates):
            break
        win_dates = dates[start:end]
        w = work.loc[win_dates]
        if len(w) < 30:
            continue
        ic_w = float(w["score_raw"].corr(w["next_ret"]))
        ret_w = np.where(w["pred"] == 1, w["next_ret"], 0.0)
        eq_w = pd.Series(1 + ret_w, index=w.index).cumprod()
        ann_ret_w = float(eq_w.iloc[-1] ** (252 / len(eq_w)) - 1)
        ann_vol_w = float(pd.Series(ret_w).std() * np.sqrt(252))
        sharpe_w = 0.0 if ann_vol_w < 1e-12 else ann_ret_w / ann_vol_w
        ic_list.append(ic_w)
        sharpe_list.append(sharpe_w)
        if (ic_w > 0.0) and (sharpe_w > 0.0):
            pass_count += 1
        total += 1

    if total == 0:
        return {
            "wfa_pass_ratio": 0.0,
            "wfa_ic_mean": np.nan,
            "wfa_ic_std": np.nan,
            "wfa_ic_neg_ratio": np.nan,
            "wfa_sharpe_mean": np.nan,
            "wfa_windows": 0.0,
        }

    ic_arr = np.asarray(ic_list, dtype=float)
    neg_ratio = float(np.mean(ic_arr < 0.0)) if len(ic_arr) else np.nan
    return {
        "wfa_pass_ratio": float(pass_count / total),
        "wfa_ic_mean": float(np.nanmean(ic_list)),
        "wfa_ic_std": float(np.nanstd(ic_list)),
        "wfa_ic_neg_ratio": neg_ratio,
        "wfa_sharpe_mean": float(np.nanmean(sharpe_list)),
        "wfa_windows": float(total),
    }


def diagnostic_w_ma_sign_effect(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    ind: Individual,
    score_sign: float,
) -> None:
    """对照：仅改 w_ma 符号/取正，看训练/验证 IC 变化（不落盘）。"""
    m_tr = backtest_with_individual(train_df, ind, score_sign=score_sign)
    m_va = backtest_with_individual(valid_df, ind, score_sign=score_sign)
    log_progress("===== w_ma 敏感性（IC 对照）=====")
    print(
        f"{'variant':>12} | {'w_ma':>10} | {'train_ic':>10} | {'valid_ic':>10} | {'valid_sharpe':>12}"
    )
    print(
        f"{'baseline':>12} | {ind.w_ma:10.4f} | {m_tr['ic']:10.4f} | {m_va['ic']:10.4f} | {m_va['sharpe']:12.4f}"
    )

    ind_pos = ind.clone()
    ind_pos.w_ma = abs(float(ind.w_ma))
    if abs(ind_pos.w_ma - ind.w_ma) > 1e-9:
        t = backtest_with_individual(train_df, ind_pos, score_sign=score_sign)
        v = backtest_with_individual(valid_df, ind_pos, score_sign=score_sign)
        print(
            f"{'w_ma->|w|':>12} | {ind_pos.w_ma:10.4f} | {t['ic']:10.4f} | {v['ic']:10.4f} | {v['sharpe']:12.4f}"
        )

    # w_ma<0 时 |w| 与 -w 相同，避免重复打印两行
    ind_flip = ind.clone()
    ind_flip.w_ma = -float(ind.w_ma)
    if abs(ind_flip.w_ma - ind.w_ma) > 1e-9 and abs(ind_flip.w_ma - ind_pos.w_ma) > 1e-9:
        t2 = backtest_with_individual(train_df, ind_flip, score_sign=score_sign)
        v2 = backtest_with_individual(valid_df, ind_flip, score_sign=score_sign)
        print(
            f"{'w_ma->-w':>12} | {ind_flip.w_ma:10.4f} | {t2['ic']:10.4f} | {v2['ic']:10.4f} | {v2['sharpe']:12.4f}"
        )


def evaluate_acceptance(
    train_metrics: Dict[str, float],
    valid_metrics: Dict[str, float],
    wfa_metrics: Dict[str, float],
    strict: bool = True,
) -> Dict[str, bool]:
    wfa_obs_ok = (
        (wfa_metrics["wfa_sharpe_mean"] >= PASS_WFA_SHARPE_OBS)
        and (wfa_metrics["wfa_ic_neg_ratio"] <= PASS_WFA_NEG_RATIO_OBS)
    )
    ir_thr = PASS_IR if strict else PASS_IR_STD
    sharpe_thr = PASS_SHARPE if strict else PASS_SHARPE_STD
    gen_gap_thr = 0.05 if strict else PASS_GEN_GAP_STD
    wfa_ok = (wfa_metrics["wfa_pass_ratio"] >= 0.70) if strict else (
        (wfa_metrics["wfa_pass_ratio"] >= PASS_WFA_PASS_RATIO_STD) or wfa_obs_ok
    )
    return {
        "IC_OK": valid_metrics["ic"] >= PASS_IC,
        "IR_OK": valid_metrics["ir"] >= ir_thr,
        "SHARPE_OK": valid_metrics["sharpe"] >= sharpe_thr,
        "MDD_OK": valid_metrics["max_drawdown"] <= PASS_MAX_DD,
        "TRADE_OK": (valid_metrics["long_ratio"] >= MIN_LONG_RATIO) and (valid_metrics["switches"] >= MIN_SWITCHES),
        "WFA_OK": wfa_ok,
        "WFA_OBS_OK": wfa_obs_ok,
        "GEN_GAP_OK": (train_metrics["ic"] - valid_metrics["ic"]) <= gen_gap_thr,
    }


def pretty_print_individual(ind: Individual) -> None:
    print("===== 最优参数 =====")
    print(f"rsi_low      : {ind.rsi_low:.2f}")
    print(f"rsi_high     : {ind.rsi_high:.2f}")
    print(f"w_rsi        : {ind.w_rsi:.4f}")
    print(f"mom_window   : {ind.mom_window}")
    print(f"ma_window    : {ind.ma_window}")
    print(f"w_mom        : {ind.w_mom:.4f}")
    print(f"w_ma         : {ind.w_ma:.4f}")
    print(f"bias         : {ind.bias:.4f}")
    print(f"pred_thres   : {ind.pred_threshold:.4f}")
    print(f"fitness      : {ind.fitness:.4f}")
    print(f"IC           : {ind.ic:.4f}")
    print(f"ACC          : {ind.acc:.4f}")
    print(f"MaxDrawdown  : {ind.max_drawdown:.4f}")
    print(f"LongRatio    : {ind.long_ratio:.4f}")
    print(f"Switches     : {int(ind.switches)}")


def build_fixed_individual() -> Individual:
    ind = Individual(
        rsi_high=float(FIXED_PARAMS["rsi_high"]),
        rsi_low=float(FIXED_PARAMS["rsi_low"]),
        w_rsi=float(FIXED_PARAMS["w_rsi"]),
        mom_window=int(FIXED_PARAMS["mom_window"]),
        ma_window=int(FIXED_PARAMS["ma_window"]),
        w_mom=float(FIXED_PARAMS["w_mom"]),
        w_ma=float(FIXED_PARAMS["w_ma"]),
        bias=float(FIXED_PARAMS["bias"]),
        pred_threshold=float(FIXED_PARAMS["pred_threshold"]),
    )
    repair_individual(ind)
    return ind


def print_v1_acceptance_template(
    mode_label: str,
    score_sign: float,
    train_metrics: Dict[str, float],
    valid_metrics: Dict[str, float],
    wfa_metrics: Dict[str, float],
    accept_std: Dict[str, bool],
    accept_strict: Dict[str, bool],
) -> None:
    pass_rate_std = sum(1 for v in accept_std.values() if v) / len(accept_std)
    pass_rate_strict = sum(1 for v in accept_strict.values() if v) / len(accept_strict)
    mode = "反向" if score_sign < 0 else "正向"
    log_progress("===== v1 验收结论模板 =====")
    print(f"版本: {mode_label}")
    print(f"方向: {mode}")
    print(f"训练IC: {train_metrics['ic']:.4f} | 验证IC: {valid_metrics['ic']:.4f}")
    print(f"训练Sharpe: {train_metrics['sharpe']:.4f} | 验证Sharpe: {valid_metrics['sharpe']:.4f}")
    print(
        f"WFA: pass_ratio={wfa_metrics['wfa_pass_ratio']:.2f}, "
        f"ic_mean={wfa_metrics['wfa_ic_mean']:.4f}, "
        f"neg_ratio={wfa_metrics['wfa_ic_neg_ratio']:.2f}, "
        f"sharpe_mean={wfa_metrics['wfa_sharpe_mean']:.4f}"
    )
    print(f"标准档通过率: {pass_rate_std:.2%}")
    print(f"严格档通过率: {pass_rate_strict:.2%}")
    print("标准档详情:")
    for k, v in accept_std.items():
        print(f"  - {k}: {'PASS' if v else 'FAIL'}")
    print("严格档详情:")
    for k, v in accept_strict.items():
        print(f"  - {k}: {'PASS' if v else 'FAIL'}")
    if pass_rate_strict >= 0.75:
        print("最终结论: 严格档可用，可作为正式版本。")
    elif pass_rate_std >= 0.75:
        print("最终结论: 标准档可用，建议作为生产候选并继续跟踪。")
    else:
        print("最终结论: 仍需优化，暂不建议定版。")


def main() -> None:
    all_t0 = time.perf_counter()
    # 按需替换为你本地米筐账号初始化方式
    # rqdatac.init("ricequant", "your_password")
    # 若在米筐研究环境内通常可直接使用，无需显式 init

    log_progress("脚本开始执行")
    df = fetch_index_data()
    log_progress(f"样本区间: {df.index.min()} ~ {df.index.max()}, 样本量: {len(df)}")
    train_df, valid_df = split_train_valid(df)
    log_progress(f"训练集: {train_df.index.min()} ~ {train_df.index.max()}, 样本量: {len(train_df)}")
    log_progress(f"验证集: {valid_df.index.min()} ~ {valid_df.index.max()}, 样本量: {len(valid_df)}")

    if USE_FIXED_PARAMS_MODE:
        mode_label = "v1_baseline_fixed"
        score_sign = float(FIXED_SCORE_SIGN)
        best = build_fixed_individual()
        _init_worker(train_df, score_sign=score_sign)
        best = evaluate_individual(best)
        log_progress(f"固定参数模式开启，方向: {'反向' if score_sign < 0 else '正向'}")
    elif ENABLE_DIRECTION_AB_TEST:
        mode_label = "v1_ga_abtest"
        log_progress("开始方向A/B测试：正向 vs 反向")
        best_pos = run_ga(train_df, seed=20260421, score_sign=1.0)
        valid_pos = backtest_with_individual(valid_df, best_pos, score_sign=1.0)
        best_neg = run_ga(train_df, seed=20260421, score_sign=-1.0)
        valid_neg = backtest_with_individual(valid_df, best_neg, score_sign=-1.0)
        choose_pos = (valid_pos["ic"], valid_pos["sharpe"]) >= (valid_neg["ic"], valid_neg["sharpe"])
        if choose_pos:
            best, score_sign = best_pos, 1.0
            log_progress(
                f"方向A/B结果：选择正向 | valid_ic={valid_pos['ic']:.4f}, valid_sharpe={valid_pos['sharpe']:.4f} "
                f"(反向 ic={valid_neg['ic']:.4f}, sharpe={valid_neg['sharpe']:.4f})"
            )
        else:
            best, score_sign = best_neg, -1.0
            log_progress(
                f"方向A/B结果：选择反向 | valid_ic={valid_neg['ic']:.4f}, valid_sharpe={valid_neg['sharpe']:.4f} "
                f"(正向 ic={valid_pos['ic']:.4f}, sharpe={valid_pos['sharpe']:.4f})"
            )
    else:
        mode_label = "v1_ga_single"
        score_sign = 1.0
        best = run_ga(train_df, seed=20260421, score_sign=score_sign)
    log_progress("最优参数如下")
    pretty_print_individual(best)
    diagnostic_w_ma_sign_effect(train_df, valid_df, best, score_sign=score_sign)

    train_metrics = backtest_with_individual(train_df, best, score_sign=score_sign)
    valid_metrics = backtest_with_individual(valid_df, best, score_sign=score_sign)
    wfa_metrics = walk_forward_validate(valid_df, best, score_sign=score_sign)
    accept_std = evaluate_acceptance(train_metrics, valid_metrics, wfa_metrics, strict=False)
    accept_strict = evaluate_acceptance(train_metrics, valid_metrics, wfa_metrics, strict=True)

    log_progress("===== 回测指标（训练区间）=====")
    for k, v in train_metrics.items():
        print(f"{k:>14}: {v:.6f}")
    log_progress("===== 回测指标（验证区间）=====")
    for k, v in valid_metrics.items():
        print(f"{k:>14}: {v:.6f}")
    signal_text_report(train_df, best, "训练集", recent_n=8, score_sign=score_sign)
    signal_text_report(valid_df, best, "验证集", recent_n=8, score_sign=score_sign)
    log_progress("===== Walk-Forward（验证集）=====")
    for k, v in wfa_metrics.items():
        print(f"{k:>14}: {v:.6f}")
    log_progress("===== 因子验收结果（标准档）=====")
    for k, v in accept_std.items():
        print(f"{k:>14}: {'PASS' if v else 'FAIL'}")
    pass_rate_std = sum(1 for v in accept_std.values() if v) / len(accept_std)
    print(f"{'pass_rate_std':>14}: {pass_rate_std:.2%}")
    log_progress("===== 因子验收结果（严格档）=====")
    for k, v in accept_strict.items():
        print(f"{k:>14}: {'PASS' if v else 'FAIL'}")
    pass_rate_strict = sum(1 for v in accept_strict.values() if v) / len(accept_strict)
    print(f"{'pass_rate_strict':>14}: {pass_rate_strict:.2%}")
    print_v1_acceptance_template(
        mode_label,
        score_sign,
        train_metrics,
        valid_metrics,
        wfa_metrics,
        accept_std,
        accept_strict,
    )
    log_progress(f"脚本执行完成，总耗时 {time.perf_counter() - all_t0:.2f}s")


if __name__ == "__main__":
    main()
