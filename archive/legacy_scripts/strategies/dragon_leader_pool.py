"""Dragon Leader Pool — 龙头股票池管理与相似度计算.

离线建立：过去出现过连续>=5个涨停板的股票，提取其第1个涨停前1个月的
分钟级量价数据 + 名称 + 题材 + 行业 4种embedding拼接，作为龙头形态池。

在线筛选：A股所有股票同样的4种embedding与龙头池计算余弦相似度，筛选买入。
"""

import hashlib
import json
import logging
import os
from datetime import date, datetime, timedelta
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Embedding dimensions (detected at load time)
MINUTE_EMB_DIM = 64  # 分钟量价统计特征 → FFT compression
NAME_EMB_DIM = 0  # BERT: set at load time
THEME_EMB_DIM = 0  # BERT: set at load time
INDUSTRY_EMB_DIM = 32  # Industry hash embedding
TOTAL_EMB_DIM = 0  # Computed after loading

# Correct data paths — V2 embeddings (bert-base-chinese, PCA 64d)
NAME_EMB_PATH = "D:/tool/dataset/source_data/name_emb_v2.json"
THEME_EMB_PATH = "D:/tool/dataset/source_data/theme_emb_v2.json"
BASE_INFO_PATH = "D:/tool/dataset/source_data/source_data/stock_base_info.json"
INDUSTRY_PATH = "D:/tool/dataset/strategy_data/sw_industry.json"
MINUTE_CACHE_PATH = "D:/tool/dataset/strategy_data/minute_emb_cache.json"


class DragonLeaderPool:
    """龙头股票池：管理embedding存储、更新、相似度检索."""

    def __init__(
        self,
        pool_path: str = "D:/tool/dataset/strategy_data/dragon_leader_pool.json",
        max_stocks: int = 100,
        min_limit_days: int = 5,
        lookback_months: int = 1,
    ):
        self.pool_path = pool_path
        self.max_stocks = max_stocks
        self.min_limit_days = min_limit_days
        self.lookback_months = lookback_months

        # Pool data: list of {code, name, embedding, themes, industry, first_limit_date, ...}
        self._pool: list[dict] = []
        # Embedding matrix for fast cosine similarity: (N, TOTAL_EMB_DIM)
        self._embeddings: Optional[np.ndarray] = None
        # Stock codes in pool order
        self._pool_codes: list[str] = []

        self._name_embeddings: dict[str, np.ndarray] = {}
        self._theme_embeddings: dict[str, np.ndarray] = {}
        self._industry_map: dict[str, str] = {}
        self._theme_map: dict[str, list[str]] = {}

    # ========== Loading / Saving ==========

    def load(self) -> bool:
        """Load pool from disk. Returns True if loaded."""
        if not os.path.exists(self.pool_path):
            logger.info(f"Pool file not found: {self.pool_path}")
            return False
        with open(self.pool_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self._pool = data.get("pool", [])
        self._embeddings = (
            np.array(data.get("embeddings", []), dtype=np.float32)
            if data.get("embeddings")
            else None
        )
        self._pool_codes = [p["code"] for p in self._pool]
        logger.info(f"Loaded {len(self._pool)} dragon leaders from {self.pool_path}")
        return True

    def save(self):
        """Save pool to disk."""
        os.makedirs(os.path.dirname(self.pool_path), exist_ok=True)
        data = {
            "pool": self._pool,
            "embeddings": self._embeddings.tolist() if self._embeddings is not None else [],
            "updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(self.pool_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved {len(self._pool)} dragon leaders to {self.pool_path}")

    # ========== Pool Building ==========

    def build_pool(
        self,
        bar_source,  # CsvDataSource for daily price data
        minute_data_dir: str = "D:/tool/dataset/quant_data",
        theme_csv: str = "D:/tool/dataset/kpl_all_sector_stocks_details.csv",
    ):
        """Scan history for dragon leaders and build embedding pool."""
        logger.info("Building dragon leader pool...")

        # Load external embeddings
        self._load_name_embeddings()
        self._load_theme_data(theme_csv)
        self._load_industry_data()

        # Step 1: Find dragon leaders — batch load all bars at once
        # Use 2-year window for sufficient limit-up detection history
        universe = bar_source.available_symbols()
        logger.info(f"Loading bar data for {len(universe)} stocks...")
        end_d = date.today()
        start_d = date(end_d.year - 2, 1, 1)
        all_bars = bar_source.get_bars(universe, start_d, end_d)

        leaders = []
        for sym in universe:
            stock_bars = all_bars.get(sym, [])
            if len(stock_bars) < 60:
                continue
            result = self._check_consecutive_limit_up(stock_bars)
            if result:
                first_date, count = result
                leaders.append(
                    {
                        "code": sym,
                        "name": self._get_stock_name(sym),
                        "first_limit_date": first_date.strftime("%Y-%m-%d"),
                        "consecutive_limit_days": count,
                    }
                )

        # Sort by recency, keep max_stocks
        leaders.sort(key=lambda x: x["first_limit_date"], reverse=True)
        leaders = leaders[: self.max_stocks]
        logger.info(f"Found {len(leaders)} dragon leaders (limit-up >= {self.min_limit_days}d)")

        # Step 2-4: Build embeddings for each leader
        pool = []
        embeddings_list = []
        for i, leader in enumerate(leaders):
            try:
                if i % 10 == 0:
                    logger.info(f"  Building embedding {i + 1}/{len(leaders)}: {leader['code']}")
                emb = self._build_leader_embedding(leader, minute_data_dir)
                if emb is not None:
                    leader["embedding_dim"] = len(emb)
                    pool.append(leader)
                    embeddings_list.append(emb)
            except Exception as e:
                logger.warning(f"Failed to build embedding for {leader['code']}: {e}")

        self._pool = pool
        self._embeddings = np.array(embeddings_list, dtype=np.float32) if embeddings_list else None
        self._pool_codes = [p["code"] for p in self._pool]
        self.save()
        logger.info(f"Built pool with {len(pool)} leaders")

    # ========== Similarity Search ==========

    def compute_similarity(
        self, query_embeddings: np.ndarray, use_minute: bool = False
    ) -> np.ndarray:
        """Compute cosine similarity between query stocks and pool leaders.

        Args:
            query_embeddings: (M, TOTAL_EMB_DIM) query stock embeddings
            use_minute: if False (default), only uses name+theme+industry dims
                       (skipping minute dims to avoid zero-padding dilution)

        Returns:
            (M, N) cosine similarity matrix
        """
        if self._embeddings is None or len(self._embeddings) == 0:
            return np.zeros((len(query_embeddings), 1), dtype=np.float32)

        if use_minute:
            pool_vecs = self._embeddings
            query_vecs = query_embeddings
        else:
            # Skip minute dimensions for both pool and query
            start = MINUTE_EMB_DIM
            pool_vecs = self._embeddings[:, start:]
            query_vecs = query_embeddings[:, start:]

        # Normalize
        pool_norm = pool_vecs / (np.linalg.norm(pool_vecs, axis=1, keepdims=True) + 1e-10)
        query_norm = query_vecs / (np.linalg.norm(query_vecs, axis=1, keepdims=True) + 1e-10)

        similarity = query_norm @ pool_norm.T  # (M, N)
        return similarity

    def screen_stocks(
        self,
        query_embeddings: np.ndarray,
        query_codes: list[str],
        min_similarity: float = 0.6,
        min_leader_count: int = 3,
        top_n: int = 15,
    ) -> list[tuple[str, float, int]]:
        """Screen stocks by similarity to dragon leaders.

        Returns:
            [(code, mean_similarity, leader_count), ...] sorted by similarity desc
        """
        sim_matrix = self.compute_similarity(query_embeddings, use_minute=True)  # (M, N)

        results = []
        for i, code in enumerate(query_codes):
            row = sim_matrix[i]
            high_sim_mask = row > min_similarity
            leader_count = high_sim_mask.sum()
            if leader_count >= min_leader_count:
                mean_sim = row[high_sim_mask].mean() if leader_count > 0 else 0.0
                results.append((code, mean_sim, int(leader_count)))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_n]

    # ========== Query Embedding Builder (for live/backtest) ==========

    def build_query_embeddings(
        self,
        codes: list[str],
        bar_source,
        minute_data_dir: str = "D:/tool/dataset/quant_data",
        current_date: Optional[date] = None,
    ) -> tuple[np.ndarray, list[str]]:
        """Build embeddings for query stocks (same format as pool).

        Returns:
            (embeddings_array (M, TOTAL_EMB_DIM), valid_codes_list)
        """
        self._load_name_embeddings()
        self._load_theme_data()
        self._load_industry_data()

        embeddings = []
        valid_codes = []
        for code in codes:
            try:
                emb = self._build_query_embedding(code, bar_source, minute_data_dir, current_date)
                if emb is not None:
                    embeddings.append(emb)
                    valid_codes.append(code)
            except Exception as e:
                logger.warning(f"Failed to build query embedding for {code}: {e}")

        if embeddings:
            return np.array(embeddings, dtype=np.float32), valid_codes
        return np.zeros((0, TOTAL_EMB_DIM), dtype=np.float32), []

    def build_query_embeddings_fast(
        self,
        codes: list[str],
    ) -> tuple[np.ndarray, list[str]]:
        """Build query embeddings using PRE-COMPUTED minute embeddings.

        All 4 components: minute(64d) + name(64d) + theme(64d) + industry(32d) = 224d.
        This is the fast path that uses cached minute data (no JSONL scanning).
        """
        global TOTAL_EMB_DIM
        self._load_name_embeddings()
        self._load_theme_data()
        self._load_theme_embeddings()
        self._load_industry_data()
        self._load_minute_cache()

        if TOTAL_EMB_DIM == 0:
            TOTAL_EMB_DIM = MINUTE_EMB_DIM + NAME_EMB_DIM + THEME_EMB_DIM + INDUSTRY_EMB_DIM

        embeddings = []
        valid_codes = []
        for code in codes:
            try:
                name_emb = self._get_name_embedding(code)
                theme_emb = self._get_theme_embedding(code)
                ind_emb = self._get_industry_embedding(code)
                minute_emb = self._get_minute_embedding(code)
                full_emb = np.concatenate([minute_emb, name_emb, theme_emb, ind_emb])
                embeddings.append(full_emb)
                valid_codes.append(code)
            except Exception as e:
                logger.warning(f"Failed to build fast query embedding for {code}: {e}")

        if embeddings:
            return np.array(embeddings, dtype=np.float32), valid_codes
        return np.zeros((0, TOTAL_EMB_DIM), dtype=np.float32), []

    def _load_minute_cache(self):
        """Load pre-computed minute embeddings."""
        if hasattr(self, "_minute_cache_loaded") and self._minute_cache_loaded:
            return
        self._minute_embs = {}
        if os.path.exists(MINUTE_CACHE_PATH):
            try:
                with open(MINUTE_CACHE_PATH, "r", encoding="utf-8") as f:
                    self._minute_embs = json.load(f)
                logger.info(f"Loaded {len(self._minute_embs)} minute embeddings from cache")
            except Exception as e:
                logger.warning(f"Failed to load minute cache: {e}")
        self._minute_cache_loaded = True

    def _get_minute_embedding(self, code: str) -> np.ndarray:
        """Get pre-computed minute embedding or zero vector."""
        clean = code.replace(".SH", "").replace(".SZ", "").replace(".BJ", "")
        for key in [code, clean, code + ".SH", code + ".SZ"]:
            emb = self._minute_embs.get(key)
            if emb is not None:
                return np.array(emb, dtype=np.float32)
        return np.zeros(MINUTE_EMB_DIM, dtype=np.float32)

    # ========== Internal: Embedding Builders ==========

    def _build_leader_embedding(self, leader: dict, minute_data_dir: str) -> Optional[np.ndarray]:
        """Build full embedding for a dragon leader stock."""
        code = leader["code"]
        first_date = datetime.strptime(leader["first_limit_date"], "%Y-%m-%d").date()

        # 1. Minute OHLCV embedding
        minute_emb = self._build_minute_embedding(code, first_date, minute_data_dir)
        if minute_emb is None:
            return None

        # 2. Name embedding
        name_emb = self._get_name_embedding(code)

        # 3. Theme embedding
        theme_emb = self._get_theme_embedding(code)

        # 4. Industry embedding
        industry_emb = self._get_industry_embedding(code)

        # Concatenate
        full_emb = np.concatenate([minute_emb, name_emb, theme_emb, industry_emb])
        return full_emb.astype(np.float32)

    def _build_query_embedding(
        self, code: str, bar_source, minute_data_dir: str, current_date: Optional[date] = None
    ) -> Optional[np.ndarray]:
        """Build full embedding for a query stock."""
        if current_date is None:
            current_date = date.today()

        # 1. Minute OHLCV embedding (use most recent 1-month data)
        minute_emb = self._build_minute_embedding(code, current_date, minute_data_dir)
        if minute_emb is None:
            return None

        # 2. Name embedding
        name_emb = self._get_name_embedding(code)

        # 3. Theme embedding
        theme_emb = self._get_theme_embedding(code)

        # 4. Industry embedding
        industry_emb = self._get_industry_embedding(code)

        full_emb = np.concatenate([minute_emb, name_emb, theme_emb, industry_emb])
        return full_emb.astype(np.float32)

    def _build_minute_embedding(
        self, code: str, end_date: date, minute_data_dir: str
    ) -> Optional[np.ndarray]:
        """Extract 1-month minute OHLCV statistical features → embedding.

        Features extracted from 1-min bars over ~20 trading days:
        - Price patterns: daily return distribution, gap ratios, intraday volatility
        - Volume patterns: volume profile, VWAP deviation, volume concentration
        - Microstructure: bid-ask spread proxy, price reversal frequency
        """
        start_date = end_date - timedelta(days=45)  # ~1.5 calendar months for safety

        # Collect minute bars from JSONL files
        # Minute data uses plain 6-digit codes (no exchange suffix)
        all_bars = []
        bar_code = code.replace(".SH", "").replace(".SZ", "").replace(".BJ", "")

        # Scan available files
        current = start_date
        while current <= end_date:
            date_str = current.strftime("%Y%m%d")
            fpath = os.path.join(minute_data_dir, f"hs_quant_base_{date_str}.json")
            if os.path.exists(fpath):
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        for line in f:
                            try:
                                item = json.loads(line)
                                if bar_code in item:
                                    bars = item[bar_code].get("d", [])
                                    if bars:
                                        all_bars.extend(bars)
                                    break
                            except json.JSONDecodeError:
                                continue
                except Exception:
                    pass
            current += timedelta(days=1)

        if len(all_bars) < 100:  # Need at least some data
            return None

        # Extract statistical features
        features = self._extract_minute_features(all_bars)
        if features is None:
            return None

        # Normalize and project to fixed dimension (use random projection as base)
        features = np.array(features, dtype=np.float32)
        features = (features - np.nanmean(features)) / (np.nanstd(features) + 1e-10)
        features = np.nan_to_num(features, 0.0)

        # Use deterministic DCT-like compression to fixed dim
        if len(features) >= MINUTE_EMB_DIM:
            # Take first MINUTE_EMB_DIM components after FFT (frequency domain)
            fft = np.abs(np.fft.rfft(features))
            if len(fft) >= MINUTE_EMB_DIM:
                emb = fft[:MINUTE_EMB_DIM]
            else:
                emb = np.pad(fft, (0, MINUTE_EMB_DIM - len(fft)))
        else:
            emb = np.pad(features, (0, MINUTE_EMB_DIM - len(features)))

        return emb.astype(np.float32)

    def _extract_minute_features(self, bars: list) -> Optional[np.ndarray]:
        """Extract statistical features from minute bar data."""
        if len(bars) < 10:
            return None

        # Parse bars into numpy arrays
        # Format: [time, open, high, low, close, volume, amount, ?, ?, ?, ?]
        closes = np.array([b[4] for b in bars], dtype=np.float32)
        volumes = np.array([b[5] for b in bars], dtype=np.float32)
        highs = np.array([b[2] for b in bars], dtype=np.float32)
        lows = np.array([b[3] for b in bars], dtype=np.float32)
        opens = np.array([b[1] for b in bars], dtype=np.float32)
        amounts = np.array([b[6] for b in bars], dtype=np.float32)

        # Returns
        returns = np.diff(closes) / (closes[:-1] + 1e-10)
        features = []

        # Price statistics (20 features)
        features.extend(
            [
                np.mean(returns),
                np.std(returns),
                np.min(returns),
                np.max(returns),
                np.percentile(returns, 5),
                np.percentile(returns, 25),
                np.percentile(returns, 75),
                np.percentile(returns, 95),
                np.mean(returns > 0),  # win rate
                np.mean(returns[returns > 0]) if (returns > 0).any() else 0,  # avg gain
                np.mean(returns[returns < 0]) if (returns < 0).any() else 0,  # avg loss
                np.sum(returns**2) * 100,  # realized variance
                (closes[-1] - closes[0]) / (closes[0] + 1e-10),  # total return
                (np.max(closes) - closes[0]) / (closes[0] + 1e-10),  # max runup
                (closes[0] - np.min(closes)) / (closes[0] + 1e-10),  # max drawdown
            ]
        )

        # Intraday patterns (15 features)
        daily_close = closes[-1]
        features.extend(
            [
                (daily_close - np.min(lows))
                / (np.max(highs) - np.min(lows) + 1e-10),  # close position
                np.mean(highs - lows) / (np.mean(closes) + 1e-10),  # avg range ratio
                np.std(highs - lows) / (np.mean(highs - lows) + 1e-10),  # range volatility
                np.mean(opens[1:] - closes[:-1]) / (np.mean(closes) + 1e-10),  # avg gap
            ]
        )

        # Volume statistics (15 features)
        features.extend(
            [
                np.mean(volumes),
                np.std(volumes),
                np.max(volumes),
                np.percentile(volumes, 90),
                np.percentile(volumes, 50),
                volumes[-1] / (np.mean(volumes[:-1]) + 1e-10)
                if len(volumes) > 1
                else 1,  # vol spike
                np.corrcoef(volumes, closes)[0, 1] if len(volumes) > 1 else 0,  # price-vol corr
                np.mean(amounts),
                np.std(amounts),
            ]
        )

        # Volatility clustering (10 features)
        if len(returns) >= 10:
            abs_ret = np.abs(returns)
            for lag in [1, 5, 10]:
                if len(abs_ret) > lag:
                    features.append(np.corrcoef(abs_ret[lag:], abs_ret[:-lag])[0, 1])
                else:
                    features.append(0)

        # Pad to consistent length
        while len(features) < 60:
            features.append(0.0)

        return np.array(features[:80], dtype=np.float32)

    # ========== Internal: Name Embedding ==========

    def _load_name_embeddings(self):
        """Load pre-computed stock name BERT embeddings.
        Format: {code: {name, emb}} where emb is a list of floats."""
        global NAME_EMB_DIM, TOTAL_EMB_DIM
        if self._name_embeddings:
            return
        if os.path.exists(NAME_EMB_PATH):
            try:
                with open(NAME_EMB_PATH, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                for code, info in raw.items():
                    emb = info.get("emb", [])
                    if emb:
                        self._name_embeddings[code] = np.array(emb, dtype=np.float32)
                if self._name_embeddings:
                    NAME_EMB_DIM = len(next(iter(self._name_embeddings.values())))
                    TOTAL_EMB_DIM = MINUTE_EMB_DIM + NAME_EMB_DIM + THEME_EMB_DIM + INDUSTRY_EMB_DIM
                logger.info(
                    f"Loaded {len(self._name_embeddings)} name embeddings, dim={NAME_EMB_DIM}"
                )
            except Exception as e:
                logger.warning(f"Failed to load name embeddings: {e}")

    def _get_name_embedding(self, code: str) -> np.ndarray:
        """Get stock name BERT embedding, or zero vector if missing."""
        if NAME_EMB_DIM == 0:
            return np.zeros(768, dtype=np.float32)
        # Try with and without exchange suffix
        for key in [
            code,
            code.replace(".SH", "").replace(".SZ", "").replace(".BJ", ""),
            code + ".SH",
            code + ".SZ",
        ]:
            emb = self._name_embeddings.get(key)
            if emb is not None and len(emb) == NAME_EMB_DIM:
                return emb
        return np.zeros(NAME_EMB_DIM, dtype=np.float32)

    def _get_stock_name(self, code: str) -> str:
        """Get stock Chinese name from base info."""
        # Try base info first
        if not hasattr(self, "_base_info"):
            self._base_info = {}
            if os.path.exists(BASE_INFO_PATH):
                try:
                    with open(BASE_INFO_PATH, "r", encoding="utf-8") as f:
                        self._base_info = json.load(f)
                except Exception:
                    pass
        for key in [
            code,
            code.replace(".SH", "").replace(".SZ", "").replace(".BJ", ""),
            code + ".SH",
            code + ".SZ",
        ]:
            info = self._base_info.get(key, {})
            name = info.get("name", "")
            if name:
                return name
        return code

    # ========== Internal: Theme Embedding ==========

    def _load_theme_data(self, theme_csv: str = ""):
        """Load KPL theme/block data for stocks."""
        if self._theme_map:
            return
        path = theme_csv or "D:/tool/dataset/kpl_all_sector_stocks_details.csv"
        if not os.path.exists(path):
            return
        try:
            import csv

            with open(path, "r", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    code = row.get("股票代码", "").strip()
                    theme = row.get("题材名称", "").strip()
                    if code and theme:
                        self._theme_map.setdefault(code, []).append(theme)
            logger.info(f"Loaded theme data: {len(self._theme_map)} stocks")
        except Exception as e:
            logger.warning(f"Failed to load theme data: {e}")

    def _load_theme_embeddings(self):
        """Load pre-computed theme/sector BERT embeddings.
        Format: {theme_name: [emb_values]} where emb_values is a list of floats."""
        global THEME_EMB_DIM, TOTAL_EMB_DIM
        if self._theme_embeddings:
            return
        if os.path.exists(THEME_EMB_PATH):
            try:
                with open(THEME_EMB_PATH, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                for theme_name, emb in raw.items():
                    if emb:
                        self._theme_embeddings[theme_name] = np.array(emb, dtype=np.float32)
                if self._theme_embeddings:
                    THEME_EMB_DIM = len(next(iter(self._theme_embeddings.values())))
                    TOTAL_EMB_DIM = MINUTE_EMB_DIM + NAME_EMB_DIM + THEME_EMB_DIM + INDUSTRY_EMB_DIM
                logger.info(
                    f"Loaded {len(self._theme_embeddings)} theme embeddings, dim={THEME_EMB_DIM}"
                )
            except Exception as e:
                logger.warning(f"Failed to load theme embeddings: {e}")

    def _get_theme_embedding(self, code: str) -> np.ndarray:
        """Aggregate theme embeddings for a stock (mean of all themes)."""
        self._load_theme_embeddings()
        clean = code.replace(".SH", "").replace(".SZ", "").replace(".BJ", "")
        themes = self._theme_map.get(clean, [])
        if not themes or not self._theme_embeddings:
            return np.zeros(THEME_EMB_DIM, dtype=np.float32)

        embs = []
        for t in themes:
            emb = self._theme_embeddings.get(t)
            if emb is not None and len(emb) == THEME_EMB_DIM:
                embs.append(emb)
        if embs:
            return np.mean(embs, axis=0)
        return np.zeros(THEME_EMB_DIM, dtype=np.float32)

    # ========== Internal: Industry Embedding ==========

    def _load_industry_data(self):
        """Load SW (申万) industry classification.
        Format: {code: sw1_industry_name}"""
        if self._industry_map:
            return
        if os.path.exists(INDUSTRY_PATH):
            try:
                with open(INDUSTRY_PATH, "r", encoding="utf-8") as f:
                    self._industry_map = json.load(f)
                logger.info(f"Loaded {len(self._industry_map)} SW industry mappings")
            except Exception as e:
                logger.warning(f"Failed to load industry data: {e}")

    def _get_industry_embedding(self, code: str) -> np.ndarray:
        """Get one-hot industry encoding compressed to embedding dim."""
        clean = code.replace(".SH", "").replace(".SZ", "").replace(".BJ", "")
        industry = self._industry_map.get(clean, self._industry_map.get(code, ""))

        # Deterministic hash-based embedding for industry strings
        # (built-in hash() is randomized per-process via PYTHONHASHSEED,
        # which breaks reproducibility between pool-build and query time)
        if industry:
            seed = int(hashlib.md5(industry.encode("utf-8")).hexdigest(), 16) % (2**31)
            rng = np.random.RandomState(seed)
            emb = rng.randn(INDUSTRY_EMB_DIM).astype(np.float32)
            emb = emb / (np.linalg.norm(emb) + 1e-10)
            return emb
        return np.zeros(INDUSTRY_EMB_DIM, dtype=np.float32)

    # ========== Limit-Up Detection ==========

    def _check_consecutive_limit_up(self, bars) -> Optional[tuple]:
        """Check if stock had >= min_limit_days consecutive limit-up days.

        A-share limit: ±10% (ST: ±5%). We check for positive limit (close ≈ prev_close * 1.10).

        Returns (first_limit_date, consecutive_count) or None.
        """
        if len(bars) < 60:
            return None

        closes = np.array([b.close for b in bars if b.close > 0])
        dates = [b.date for b in bars if b.close > 0]

        if len(closes) < 60:
            return None

        # Find limit-up days (close >= prev_close * 1.098, within rounding)
        limit_up = np.zeros(len(closes), dtype=bool)
        for i in range(1, len(closes)):
            if closes[i - 1] > 0:
                ret = closes[i] / closes[i - 1] - 1
                limit_up[i] = ret >= 0.098  # >= 9.8% (allow for rounding)

        # Find consecutive sequences
        count = 0
        best_start = None
        best_count = 0
        for i in range(len(limit_up)):
            if limit_up[i]:
                count += 1
                if count > best_count:
                    best_count = count
                    best_start = i - count + 1
            else:
                count = 0

        if best_count >= self.min_limit_days and best_start is not None and best_start > 0:
            return (dates[best_start], best_count)
        return None
