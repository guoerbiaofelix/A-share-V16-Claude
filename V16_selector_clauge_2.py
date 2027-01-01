# -*- coding: utf-8 -*-
import argparse
import os
import time
from datetime import date, datetime, timedelta

import baostock as bs
import pandas as pd

OUTPUT_DIR = "results"
LOOKBACK_DAYS = 365
MIN_TRADING_BARS = 120
REQUEST_INTERVAL = 0.08
MAX_RETRIES = 4

HISTORY_FIELDS = (
    "date,code,open,high,low,close,volume,amount,"
    "tradestatus,isST"
)

RESULT_COLUMNS = [
    "代码", "名称", "突破日期", "最新日期", "收盘价",
    "MA5", "MA10", "MA20", "量比前5日均量",
    "MACD柱", "MACD柱前一日", "MACD柱变化", "回踩均线", "突破距今交易日", "放量阳线"
]

KLINE_COLUMNS = [
    "代码", "名称", "突破日期", "距突破交易日", "date",
    "open", "high", "low", "close", "volume",
    "MA5", "MA10", "MA20", "前5日均量", "MACD柱", "MACD柱前一日", "MACD柱变化"
]


def response_to_df(response):
    if response.error_code != "0":
        raise RuntimeError(
            f"BaoStock错误 {response.error_code}: {response.error_msg}"
        )
    rows = []
    while response.next():
        rows.append(response.get_row_data())
    return pd.DataFrame(rows, columns=response.fields)


def is_st_or_delisted(name):
    text = str(name)
    return ("ST" in text.upper()) or ("退" in text)


def get_latest_trade_date():
    today = date.today()
    start = today - timedelta(days=60)
    rs = bs.query_trade_dates(
        start_date=start.strftime("%Y-%m-%d"),
        end_date=today.strftime("%Y-%m-%d")
    )
    calendar = response_to_df(rs)
    if calendar.empty:
        raise RuntimeError("交易日历为空")

    trading = calendar[
        calendar["is_trading_day"].astype(str) == "1"
    ]
    if trading.empty:
        raise RuntimeError("没有找到最近交易日")

    return str(trading.iloc[-1]["calendar_date"])


def get_mainboard_stocks(trade_date):
    rs = bs.query_all_stock(day=trade_date)
    stocks = response_to_df(rs)
    if stocks.empty:
        raise RuntimeError("股票名单为空")

    required = {"code", "tradeStatus", "code_name"}
    missing = required.difference(stocks.columns)
    if missing:
        raise RuntimeError(
            f"股票名单缺少字段 {sorted(missing)}；"
            f"实际字段：{list(stocks.columns)}"
        )

    prefixes = (
        "sh.600", "sh.601", "sh.603", "sh.605",
        "sz.000", "sz.001", "sz.002", "sz.003"
    )
    stocks = stocks[
        stocks["code"].astype(str).str.startswith(prefixes)
    ].copy()
    stocks = stocks[
        stocks["tradeStatus"].astype(str) == "1"
    ].copy()
    stocks = stocks[
        ~stocks["code_name"].apply(is_st_or_delisted)
    ].copy()

    return stocks.reset_index(drop=True)


def calculate_macd_hist(close):
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    return (dif - dea) * 2


def evaluate_stock(history, expected_date):
    if history.empty:
        return None, None, "无行情数据"

    df = history.copy()
    numeric_columns = ["open", "high", "low", "close", "volume"]
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["date"] = df["date"].astype(str)
    df = df.dropna(subset=numeric_columns).sort_values("date").reset_index(drop=True)

    if df.empty:
        return None, None, "行情数值无效"

    latest = df.iloc[-1]
    if latest["date"] != expected_date:
        return None, None, "基准日无数据"
    if "tradestatus" in df.columns and str(latest["tradestatus"]) != "1":
        return None, None, "基准日停牌"
    if "isST" in df.columns and str(latest["isST"]) == "1":
        return None, None, "基准日为ST"

    if "tradestatus" in df.columns:
        df = df[df["tradestatus"].astype(str) == "1"].copy()
    if "isST" in df.columns:
        df = df[df["isST"].astype(str) != "1"].copy()

    df = df.sort_values("date").reset_index(drop=True)
    if len(df) <= MIN_TRADING_BARS or df.iloc[-1]["date"] != expected_date:
        return None, None, "上市交易日不足（需超过120）"

    close = df["close"]
    high = df["high"]
    volume = df["volume"]

    df["MA5"] = close.rolling(5).mean()
    df["MA10"] = close.rolling(10).mean()
    df["MA20"] = close.rolling(20).mean()
    df["前5日均量"] = volume.shift(1).rolling(5).mean()
    df["MACD柱"] = calculate_macd_hist(close)
    df["MACD柱前一日"] = df["MACD柱"].shift(1)
    df["MACD柱变化"] = df["MACD柱"] - df["MACD柱前一日"]

    i = len(df) - 1
    today_row = df.iloc[i]
    prev_row = df.iloc[i - 1]

    needed = ["MA5", "MA10", "MA20", "前5日均量", "MACD柱", "MACD柱前一日"]
    if today_row[needed].isna().any():
        return None, None, "指标数据不足"
    if today_row["前5日均量"] <= 0:
        return None, None, "前5日均量无效"

    near_ma5 = abs(today_row["low"] / today_row["MA5"] - 1) <= 0.015
    near_ma10 = abs(today_row["low"] / today_row["MA10"] - 1) <= 0.015

    macd_improving = today_row["MACD柱"] > prev_row["MACD柱"]

    pullback_ok = (
        (near_ma5 or near_ma10)
        and today_row["close"] >= today_row["MA5"]
        and today_row["close"] >= today_row["MA20"] * 0.97
        and today_row["volume"] < today_row["前5日均量"] * 0.90
        and macd_improving
    )
    if not pullback_ok:
        failed = []
        if not (near_ma5 or near_ma10):
            failed.append("最低价未靠近MA5/MA10")
        if not (today_row["close"] >= today_row["MA5"]):
            failed.append("收盘低于MA5")
        if not (today_row["close"] >= today_row["MA20"] * 0.97):
            failed.append("收盘低于MA20的97%")
        if not (today_row["volume"] < today_row["前5日均量"] * 0.90):
            failed.append("未缩量")
        if not macd_improving:
            failed.append("MACD柱未改善")
        return None, None, "；".join(failed)

    breakout_index = None
    first_index = max(20, i - 15)
    last_index = i - 4

    for j in range(last_index, first_index - 1, -1):
        prior_high = high.iloc[j - 20:j].max()
        prior_volume = volume.iloc[j - 5:j].mean()

        if pd.isna(prior_high) or pd.isna(prior_volume):
            continue
        if prior_volume <= 0:
            continue

        if high.iloc[j] > prior_high and volume.iloc[j] > prior_volume * 1.30:
            breakout_index = j
            break

    if breakout_index is None:
        return None, None, "4-15日内无放量突破"

    # 突破后到最新日，任一天收盘低于MA20的97%即视为破位
    after = df.iloc[breakout_index + 1:]
    if (after["close"] < after["MA20"] * 0.97).any():
        return None, None, "突破后中途跌破MA20的97%"

    # 仅作标记、不参与筛选：阳线且成交量大于前一日
    stabilized = (
        today_row["close"] > today_row["open"]
        and today_row["volume"] > prev_row["volume"]
    )

    kline = df.iloc[breakout_index:].copy()
    kline["突破日期"] = str(df.iloc[breakout_index]["date"])
    kline["距突破交易日"] = range(len(kline))

    result = {
        "突破日期": str(df.iloc[breakout_index]["date"]),
        "最新日期": str(today_row["date"]),
        "收盘价": round(float(today_row["close"]), 3),
        "MA5": round(float(today_row["MA5"]), 3),
        "MA10": round(float(today_row["MA10"]), 3),
        "MA20": round(float(today_row["MA20"]), 3),
        "量比前5日均量": round(
            float(today_row["volume"] / today_row["前5日均量"]), 3
        ),
        "MACD柱": round(float(today_row["MACD柱"]), 5),
        "MACD柱前一日": round(float(today_row["MACD柱前一日"]), 5),
        "MACD柱变化": round(float(today_row["MACD柱变化"]), 5),
        "回踩均线": "MA5" if near_ma5 else "MA10",
        "放量阳线": "是" if stabilized else "否",
        "突破距今交易日": i - breakout_index
    }
    return result, kline, ""


def get_history(code, start_date, end_date):
    last_err = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            rs = bs.query_history_k_data_plus(
                code,
                HISTORY_FIELDS,
                start_date=start_date,
                end_date=end_date,
                frequency="d",
                adjustflag="2"
            )
            return response_to_df(rs)
        except Exception as exc:
            last_err = exc
            if attempt < MAX_RETRIES:
                time.sleep(2 * (attempt + 1))
                # 连接断开后必须重新登录，否则后面会一直失败
                try:
                    bs.logout()
                except Exception:
                    pass
                bs.login()
    raise last_err


def load_old_results(path):
    old = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    if "代码" not in old.columns:
        raise ValueError(f"旧结果缺少“代码”列：{list(old.columns)}")
    old["代码"] = old["代码"].str.extract(r"(\d+)", expand=False).str.zfill(6)
    return old.dropna(subset=["代码"]).drop_duplicates("代码")


def compare_results(old, new, reasons, path):
    old_map = {r["代码"]: r for r in old.to_dict("records")}
    new_map = {r["代码"]: r for r in new.to_dict("records")}
    rows = []
    for code in sorted(set(old_map) | set(new_map)):
        o, n = old_map.get(code, {}), new_map.get(code, {})
        status = "保留" if o and n else ("移除" if o else "新增")
        rows.append({
            "代码": code,
            "名称": n.get("名称", o.get("名称", "")),
            "对比结果": status,
            "原突破日期": o.get("突破日期", ""),
            "原最新日期": o.get("最新日期", ""),
            "新突破日期": n.get("突破日期", ""),
            "新最新日期": n.get("最新日期", ""),
            "移除原因": reasons.get(code, "不在本次股票范围（停牌/ST/退市/非主板）")
            if status == "移除" else ""
        })
    table = pd.DataFrame(rows, columns=[
        "代码", "名称", "对比结果", "原突破日期", "原最新日期",
        "新突破日期", "新最新日期", "移除原因"
    ])
    table.to_csv(path, index=False, encoding="utf-8-sig")
    print(
        f"原结果 {len(old_map)} 只，本次 {len(new_map)} 只；",
        table["对比结果"].value_counts().to_dict()
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", help="原46只结果的CSV路径")
    parser.add_argument("--date", help="扫描基准日 YYYY-MM-DD")
    args = parser.parse_args()

    old_df = load_old_results(args.old) if args.old else None

    login_result = bs.login()
    print("BaoStock登录：", login_result.error_code, login_result.error_msg)
    if login_result.error_code != "0":
        raise RuntimeError("BaoStock登录失败")

    try:
        trade_date = args.date or get_latest_trade_date()
        out_dir = os.path.join(
            OUTPUT_DIR,
            f"{trade_date}_{datetime.now():%Y%m%d_%H%M%S}"
        )
        os.makedirs(out_dir)
        print("扫描基准日期：", trade_date)

        stocks = get_mainboard_stocks(trade_date)
        total = len(stocks)
        print("沪深主板待扫描数量：", total)

        stocks.to_csv(
            os.path.join(out_dir, "V16_主板股票名单.csv"),
            index=False,
            encoding="utf-8-sig"
        )

        end_day = datetime.strptime(trade_date, "%Y-%m-%d").date()
        start_date = (end_day - timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")

        selected = []
        klines = []
        reasons = {}
        valid_count = 0
        failures = []

        for number, stock in enumerate(stocks.to_dict("records"), start=1):
            code = str(stock["code"])
            name = str(stock["code_name"])
            short_code = code.split(".")[-1]

            try:
                history = get_history(code, start_date, trade_date)
                picked, kline, reason = evaluate_stock(history, trade_date)
                reasons[short_code] = reason
                if reason not in ("无行情数据", "基准日无数据", "行情数值无效"):
                    valid_count += 1

                if picked is not None:
                    picked["代码"] = short_code
                    picked["名称"] = name
                    selected.append(picked)
                    kline["代码"] = short_code
                    kline["名称"] = name
                    klines.append(kline)

            except Exception as exc:
                reasons[short_code] = "接口失败，无法判断"
                failures.append({
                    "代码": code,
                    "名称": name,
                    "错误": f"{type(exc).__name__}: {exc}"
                })

            if number % 100 == 0 or number == total:
                print(
                    f"扫描进度：{number}/{total}；"
                    f"命中：{len(selected)}；"
                    f"失败：{len(failures)}"
                )

            time.sleep(REQUEST_INTERVAL)

        result_df = pd.DataFrame(selected, columns=RESULT_COLUMNS)
        if not result_df.empty:
            result_df = result_df.sort_values(
                ["突破距今交易日", "量比前5日均量"],
                ascending=[True, True]
            )

        result_df.to_csv(
            os.path.join(out_dir, "V16选股结果.csv"),
            index=False,
            encoding="utf-8-sig"
        )

        # 另存一份名单到固定目录，方便下载
        list_dir = os.path.join(OUTPUT_DIR, "选股名单")
        os.makedirs(list_dir, exist_ok=True)
        result_df.to_csv(
            os.path.join(list_dir, f"V16选股名单_{trade_date}.csv"),
            index=False,
            encoding="utf-8-sig"
        )

        pd.DataFrame(failures, columns=["代码", "名称", "错误"]).to_csv(
            os.path.join(out_dir, "V16扫描失败记录.csv"),
            index=False,
            encoding="utf-8-sig"
        )

        kline_df = (
            pd.concat(klines, ignore_index=True)
            if klines else pd.DataFrame(columns=KLINE_COLUMNS)
        )
        kline_df.reindex(columns=KLINE_COLUMNS).to_csv(
            os.path.join(out_dir, "V16突破后逐日K线.csv"),
            index=False,
            encoding="utf-8-sig"
        )

        if total and valid_count < total * 0.9:
            print(
                f"警告：仅 {valid_count}/{total} 只取到基准日数据，"
                "数据可能尚未更新，结果和对比不可用"
            )
        if old_df is not None:
            compare_results(
                old_df, result_df, reasons,
                os.path.join(out_dir, "V16新旧对比.csv")
            )

        print("----------------------------------------")
        print("V16全市场扫描结束")
        print("扫描基准日期：", trade_date)
        print("主板股票数量：", total)
        print("符合条件数量：", len(result_df))
        print("接口失败数量：", len(failures))
        print("结果目录：", out_dir)
        if failures:
            print("警告：部分股票接口失败，扫描结果可能不完整")
        print("----------------------------------------")

    finally:
        bs.logout()


if __name__ == "__main__":
    main()
