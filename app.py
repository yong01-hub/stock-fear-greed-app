import html
import re
import time
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ================= 기본 설정 =================
MODEL_ID = "IDWTSTWOF/kcbert-stock-fear-greed"
MAX_LEN = 128
KST = timezone(timedelta(hours=9))
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7",
}
LABEL_NAMES = {
    1: "1 · 극단적 공포",
    2: "2 · 공포",
    3: "3 · 중립",
    4: "4 · 탐욕",
    5: "5 · 극단적 탐욕",
}
LABEL_COLORS = {
    1: "#1d4ed8",
    2: "#60a5fa",
    3: "#9ca3af",
    4: "#fb923c",
    5: "#dc2626",
}
SPAM_PATTERN = re.compile(
    r"(리딩방|무료\s*리딩|카톡\s*방|오픈\s*채팅|텔레그램|t\.me/|bit\.ly/|무료\s*추천주|급등주\s*무료)",
    re.IGNORECASE,
)
# ============================================

st.set_page_config(
    page_title="종토방 공포·탐욕 지수 분석기",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource(show_spinner="KcBERT 공포·탐욕 모델을 불러오는 중입니다 (최초 1회 약 30초)...")
def load_model():
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        low_cpu_mem_usage=True,
    )
    model.eval()
    return tokenizer, model


@st.cache_data(ttl=300, show_spinner=False)
def search_naver_stocks(query: str):
    """네이버 증권 자동완성 API로 국내·해외 종목 검색"""
    q = query.strip()
    if not q:
        return []
    url = "https://ac.stock.naver.com/ac"
    params = {"q": q, "target": "stock", "st": "111"}
    try:
        res = requests.get(
            url,
            params=params,
            headers={**HEADERS, "Referer": "https://m.stock.naver.com/"},
            timeout=8,
        )
        res.raise_for_status()
        items = res.json().get("items", [])
    except Exception:
        return []

    results = []
    seen = set()
    for it in items:
        code = str(it.get("code", "")).strip()
        reuters_code = str(it.get("reutersCode") or code).strip()
        name = str(it.get("name", "")).strip()
        nation = str(it.get("nationCode", "KOR")).strip()
        market = str(it.get("typeName") or it.get("typeCode") or nation).strip()
        if not name or not reuters_code or reuters_code in seen:
            continue
        seen.add(reuters_code)
        results.append(
            {
                "name": name,
                "code": code,
                "reuters_code": reuters_code,
                "nation": nation,
                "market": market,
                "display": f"{name} ({code} · {market})",
            }
        )
    return results[:15]


def clean_html_text(raw: str) -> str:
    text = html.unescape(str(raw or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_post_date(raw_date, today_kst: date):
    if raw_date is None:
        return None
    if isinstance(raw_date, (int, float)):
        ts = raw_date / 1000.0 if raw_date > 1e11 else float(raw_date)
        try:
            return datetime.fromtimestamp(ts, tz=KST).date()
        except Exception:
            return None

    s = str(raw_date).strip()
    if not s:
        return None

    m = re.search(r"(\d{4})[-./](\d{1,2})[-./](\d{1,2})", s)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None

    m2 = re.search(r"(?<!\d)(\d{2})[-./](\d{1,2})[-./](\d{1,2})", s)
    if m2:
        try:
            return date(2000 + int(m2.group(1)), int(m2.group(2)), int(m2.group(3)))
        except ValueError:
            return None

    if re.fullmatch(r"\d{1,2}:\d{2}(:\d{2})?", s) or any(
        k in s for k in ("방금", "초 전", "분 전", "시간 전")
    ):
        return today_kst
    if "어제" in s:
        return today_kst - timedelta(days=1)
    return None


def _get_item_date(it: dict, today_kst: date):
    raw_dt = (
        it.get("writtenAt")
        or it.get("createdAt")
        or it.get("date")
        or it.get("createdDate")
        or it.get("writeDate")
        or ""
    )
    return raw_dt, parse_post_date(raw_dt, today_kst)


def _extract_posts_and_offset(payload):
    items = []
    next_offset = None
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        result = payload.get("result")
        container = result if isinstance(result, dict) else payload
        if isinstance(result, list):
            items = result
        else:
            for key in ("posts", "discussions", "items", "list", "data"):
                val = container.get(key)
                if isinstance(val, list):
                    items = val
                    break
        for k in ("lastOffset", "nextOffset", "lastOrderNo", "nextCursor"):
            if container.get(k) not in (None, ""):
                next_offset = container.get(k)
                break
    return items, next_offset


def _request_discuss_page(
    session: requests.Session,
    stock: dict,
    offset=None,
    size_candidates=(100, 50, 30, 20),
):
    is_kor = stock["nation"] == "KOR"
    discussion_type = "domesticStock" if is_kor else "foreignStock"
    item_code = stock["code"] if is_kor else stock["reuters_code"]
    referer = (
        f"https://m.stock.naver.com/domestic/stock/{item_code}/discuss"
        if is_kor
        else f"https://m.stock.naver.com/worldstock/stock/{item_code}/discuss"
    )
    req_headers = {
        **HEADERS,
        "Referer": referer,
        "Accept": "application/json, text/plain, */*",
    }
    url = "https://m.stock.naver.com/front-api/discussion/list"

    for size_try in size_candidates:
        params = {
            "discussionType": discussion_type,
            "itemCode": item_code,
            "pageSize": size_try,
        }
        if offset not in (None, ""):
            params["offset"] = offset
        try:
            r = session.get(url, params=params, headers=req_headers, timeout=10)
            if r.status_code != 200:
                continue
            items, next_offset = _extract_posts_and_offset(r.json())
            if items:
                return items, next_offset, size_try
        except Exception:
            continue
    return [], None, None


def _jump_to_target_date_offset(
    session: requests.Session,
    stock: dict,
    target_date: date,
    today_kst: date,
    debug_logs: list,
    status_slot=None,
):
    """이진 탐색으로 목표 날짜 직전의 offset(음수 글번호)을 빠르게 탐색"""
    items, _, _ = _request_discuss_page(session, stock, offset=None, size_candidates=(20,))
    if not items:
        debug_logs.append("[점프] 최신 글 조회 실패")
        return None

    _, latest_dt = _get_item_date(items[0], today_kst)
    order_no = items[0].get("orderNo")
    if latest_dt is None or order_no is None:
        return None

    # 최신 글이 이미 목표 날짜 이하이면 점프 불필요
    if latest_dt <= target_date:
        return None

    high_id = abs(int(order_no))
    days_diff = max(1, (latest_dt - target_date).days)
    step = max(50_000, days_diff * 150_000)
    low_id = max(1, high_id - step)

    # 1단계: 목표 날짜보다 과거인 지점(low_id)까지 지수 점프
    for i in range(12):
        if status_slot is not None:
            status_slot.caption(f"목표 날짜({target_date}) 위치 탐색 중... (1단계 점프 {i + 1}회)")
        probe_items, _, _ = _request_discuss_page(
            session, stock, offset=-low_id, size_candidates=(20,)
        )
        if not probe_items:
            break
        _, p_dt = _get_item_date(probe_items[0], today_kst)
        if p_dt is None or p_dt <= target_date:
            break
        high_id = low_id
        step *= 2
        low_id = max(1, high_id - step)

    # 2단계: low_id(과거/목표) ~ high_id(최신) 구간 이진 탐색
    for i in range(14):
        if high_id - low_id <= 3_000:
            break
        mid_id = (low_id + high_id) // 2
        if status_slot is not None:
            status_slot.caption(f"목표 날짜({target_date}) 위치 정밀 탐색 중... ({i + 1}/14)")
        probe_items, _, _ = _request_discuss_page(
            session, stock, offset=-mid_id, size_candidates=(20,)
        )
        if not probe_items:
            low_id = mid_id
            continue
        _, p_dt = _get_item_date(probe_items[0], today_kst)
        if p_dt is None or p_dt <= target_date:
            low_id = mid_id
        else:
            high_id = mid_id

    debug_logs.append(f"[이진 탐색 완료] 시작 offset={-high_id} (구간 폭={high_id - low_id:,})")
    return -high_id


def fetch_naver_posts(
    stock: dict,
    target_date: date,
    limit: int = 50,
    max_pages: int = 30,
    status_slot=None,
):
    """이진 탐색으로 목표 날짜로 점프한 뒤 최대 limit건 수집"""
    today_kst = datetime.now(KST).date()
    session = requests.Session()
    collected = []
    seen_ids = set()
    debug_logs = []

    offset = _jump_to_target_date_offset(
        session, stock, target_date, today_kst, debug_logs, status_slot=status_slot
    )

    prev_first_id = None
    active_size = None
    oldest_seen_date = None
    pages_scanned = 0

    for page in range(1, max_pages + 1):
        size_candidates = (active_size,) if active_size else (100, 50, 30, 20)
        items, next_offset, used_size = _request_discuss_page(
            session, stock, offset=offset, size_candidates=size_candidates
        )
        if not items:
            break

        pages_scanned = page
        if used_size:
            active_size = used_size

        first_id = str(items[0].get("id") or items[0].get("discussionId") or "")
        if prev_first_id and first_id == prev_first_id:
            break
        prev_first_id = first_id

        page_new_dates = []
        last_order_no = None
        last_id = None

        for it in items:
            post_id = str(it.get("id") or it.get("discussionId") or it.get("nid") or "")
            order_no = it.get("orderNo")
            if post_id:
                last_id = post_id
            if order_no not in (None, ""):
                last_order_no = order_no

            raw_dt, post_dt = _get_item_date(it, today_kst)
            if post_dt is None:
                continue

            if oldest_seen_date is None or post_dt < oldest_seen_date:
                oldest_seen_date = post_dt

            dedup_key = post_id if post_id else f"{raw_dt}_{str(it.get('title', ''))[:25]}"
            if dedup_key in seen_ids:
                continue
            seen_ids.add(dedup_key)
            page_new_dates.append(post_dt)

            if post_dt != target_date:
                continue

            title = clean_html_text(it.get("title", ""))
            body = clean_html_text(
                it.get("contents")
                or it.get("contentSwReplacedButImg")
                or it.get("content")
                or it.get("body")
                or ""
            )
            doc = f"{title} {body}".strip() if body and body != title else title

            if len(doc) < 2 or SPAM_PATTERN.search(doc):
                continue

            collected.append(
                {
                    "id": post_id,
                    "written_at": str(raw_dt),
                    "title": title,
                    "document": doc,
                }
            )
            if len(collected) >= limit:
                break

        if status_slot is not None:
            status_slot.caption(
                f"수집 중... {page}/{max_pages}페이지 · 현재 도달 날짜: {oldest_seen_date} · 수집: {len(collected)}/{limit}건"
            )

        if len(collected) >= limit:
            break
        if not page_new_dates or max(page_new_dates) < target_date:
            break

        candidate_offset = (
            next_offset
            if next_offset not in (None, "")
            else (last_order_no if last_order_no not in (None, "") else last_id)
        )
        if candidate_offset in (None, "") or str(candidate_offset) == str(offset):
            break
        offset = candidate_offset
        time.sleep(0.05)

    debug_logs.append(
        f"[수집 요약] {pages_scanned}페이지 탐색 | 도달 최저 날짜: {oldest_seen_date} | 목표({target_date}) 수집: {len(collected)}건"
    )
    return pd.DataFrame(collected), debug_logs


def predict_sentiment(df: pd.DataFrame, tokenizer, model, batch_size: int = 16) -> pd.DataFrame:
    """KcBERT 5단계 추론 (CPU 메모리 절약용 소배치 처리)"""
    texts = df["document"].tolist()
    preds, confs, exp_scores = [], [], []
    weights = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[i : i + batch_size],
                truncation=True,
                padding=True,
                max_length=MAX_LEN,
                return_tensors="pt",
            )
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1)
            conf, idx = probs.max(dim=-1)
            expected = (probs * weights).sum(dim=-1)

            preds.extend((idx.numpy() + 1).tolist())
            confs.extend(conf.numpy().tolist())
            exp_scores.extend(expected.numpy().tolist())

    out = df.copy()
    out["score"] = preds
    out["label_name"] = out["score"].map(LABEL_NAMES)
    out["confidence"] = [round(c * 100, 1) for c in confs]
    out["expected_score"] = [round(s, 2) for s in exp_scores]
    return out


def get_zone_info(index_val: float):
    if index_val < 1.8:
        return "극단적 공포 (Extreme Fear)", "#1d4ed8"
    if index_val < 2.6:
        return "공포 (Fear)", "#3b82f6"
    if index_val <= 3.4:
        return "중립 (Neutral)", "#6b7280"
    if index_val <= 4.2:
        return "탐욕 (Greed)", "#f97316"
    return "극단적 탐욕 (Extreme Greed)", "#dc2626"


def make_gauge_chart(index_val: float, zone_color: str):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=index_val,
            number={"valueformat": ".2f", "font": {"size": 46}},
            title={"text": "언어 기반 공포·탐욕 지수 (1.0 ~ 5.0)", "font": {"size": 16}},
            gauge={
                "axis": {"range": [1, 5], "tickvals": [1, 2, 3, 4, 5]},
                "bar": {"color": zone_color, "thickness": 0.28},
                "steps": [
                    {"range": [1.0, 1.8], "color": "#dbeafe"},
                    {"range": [1.8, 2.6], "color": "#eff6ff"},
                    {"range": [2.6, 3.4], "color": "#f3f4f6"},
                    {"range": [3.4, 4.2], "color": "#ffedd5"},
                    {"range": [4.2, 5.0], "color": "#fee2e2"},
                ],
            },
        )
    )
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def make_dist_chart(df_pred: pd.DataFrame):
    counts = [int((df_pred["score"] == k).sum()) for k in [1, 2, 3, 4, 5]]
    labels = [LABEL_NAMES[k] for k in [1, 2, 3, 4, 5]]
    colors = [LABEL_COLORS[k] for k in [1, 2, 3, 4, 5]]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=counts,
            marker_color=colors,
            text=counts,
            textposition="outside",
        )
    )
    fig.update_layout(
        title="감정 강도별 게시글 분포 (건)",
        height=300,
        margin=dict(l=20, r=20, t=50, b=20),
        yaxis_title="게시글 수",
    )
    return fig


# ================= 화면 UI =================
st.title("📊 네이버 종토방 공포·탐욕 지수 분석기")
st.caption(
    f"Fine-tuned KcBERT (`{MODEL_ID}`) 기반 | 국내·미국 종목 실시간 토론방 감정 강도(1~5점) 분석"
)

with st.sidebar:
    st.header("조회 설정")
    keyword = st.text_input("종목명 또는 티커 검색", value="삼성전자", placeholder="예: 삼성전자, 엔비디아, TSLA")
    candidates = search_naver_stocks(keyword)

    selected_stock = None
    if candidates:
        selected_stock = st.selectbox(
            "종목 선택",
            options=candidates,
            format_func=lambda x: x["display"],
        )
    elif keyword.strip():
        st.warning("검색된 종목이 없습니다. 정확한 종목명이나 티커를 입력해 주세요.")

    today_kst = datetime.now(KST).date()
    target_date = st.date_input("분석 날짜 (한국시간 기준)", value=today_kst, max_value=today_kst)
    post_limit = st.slider("분석할 게시글 수", min_value=10, max_value=100, value=50, step=10)
    run_btn = st.button("공포·탐욕 지수 분석 실행", type="primary", use_container_width=True)

    st.divider()
    st.markdown(
        """
        **점수 기준**
        - **1점**: 극단적 공포 (패닉·절망·욕설)
        - **2점**: 공포 (하락 우려·매도/숏)
        - **3점**: 중립 (시황·질문·잡담)
        - **4점**: 탐욕 (상승 기대·매수/추매)
        - **5점**: 극단적 탐욕 (강한 확신·환호)
        """
    )

if run_btn:
    if not selected_stock:
        st.error("먼저 사이드바에서 분석할 종목을 선택해 주세요.")
        st.stop()

    tokenizer, model = load_model()

    status_slot = st.empty()
    with st.spinner(f"[{selected_stock['name']}] {target_date} 종토방 글을 수집하는 중..."):
        df_posts, debug_logs = fetch_naver_posts(
            selected_stock, target_date, limit=post_limit, status_slot=status_slot
        )
    status_slot.empty()

    if df_posts.empty:
        st.warning(
            f"**{selected_stock['name']}**의 **{target_date}** 게시글을 찾지 못했습니다."
        )
        with st.expander("수집 진단 로그 (문제 해결용)", expanded=True):
            st.code("\n".join(debug_logs) if debug_logs else "로그 없음")
        st.stop()

    with st.spinner(f"수집된 {len(df_posts)}건의 글을 KcBERT로 분석하는 중..."):
        df_res = predict_sentiment(df_posts, tokenizer, model)

    fg_index = float(df_res["score"].mean())
    fg_expected = float(df_res["expected_score"].mean())
    zone_label, zone_color = get_zone_info(fg_index)
    fear_ratio = (df_res["score"] <= 2).mean() * 100
    greed_ratio = (df_res["score"] >= 4).mean() * 100

    st.subheader(f"{selected_stock['name']} ({selected_stock['code']}) · {target_date}")
    if len(df_res) < 10:
        st.info(f"해당 날짜의 유효 게시글이 {len(df_res)}건으로 표본이 적어 지수 해석에 주의가 필요합니다.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("공포·탐욕 지수 (평균)", f"{fg_index:.2f} / 5.00", delta=zone_label)
    m2.metric("확률 가중 지수", f"{fg_expected:.2f} / 5.00")
    m3.metric("공포 비율 (1~2점)", f"{fear_ratio:.1f}%")
    m4.metric("탐욕 비율 (4~5점)", f"{greed_ratio:.1f}%", delta=f"총 {len(df_res)}건 분석")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(make_gauge_chart(fg_index, zone_color), use_container_width=True)
    with c2:
        st.plotly_chart(make_dist_chart(df_res), use_container_width=True)

    st.divider()
    col_fear, col_greed = st.columns(2)

    with col_fear:
        st.markdown("#### 🥶 대표 공포 게시글 (1~2점)")
        fear_df = df_res[df_res["score"] <= 2].sort_values(
            ["score", "confidence"], ascending=[True, False]
        ).head(5)
        if fear_df.empty:
            st.caption("공포(1~2점)로 분류된 게시글이 없습니다.")
        else:
            for _, row in fear_df.iterrows():
                st.error(f"**[{row['label_name']} · 확신도 {row['confidence']}%]** {row['document'][:160]}")

    with col_greed:
        st.markdown("#### 🔥 대표 탐욕 게시글 (4~5점)")
        greed_df = df_res[df_res["score"] >= 4].sort_values(
            ["score", "confidence"], ascending=[False, False]
        ).head(5)
        if greed_df.empty:
            st.caption("탐욕(4~5점)으로 분류된 게시글이 없습니다.")
        else:
            for _, row in greed_df.iterrows():
                st.success(f"**[{row['label_name']} · 확신도 {row['confidence']}%]** {row['document'][:160]}")

    with st.expander(f"전체 분석 결과 보기 ({len(df_res)}건)"):
        show_df = df_res[["written_at", "label_name", "score", "confidence", "document"]].rename(
            columns={
                "written_at": "작성시각",
                "label_name": "판정 등급",
                "score": "점수",
                "confidence": "확신도(%)",
                "document": "게시글 내용",
            }
        )
        st.dataframe(show_df, use_container_width=True, hide_index=True)
        csv_bytes = show_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        st.download_button(
            label="분석 결과 CSV 다운로드",
            data=csv_bytes,
            file_name=f"{selected_stock['name']}_{target_date}_fear_greed.csv",
            mime="text/csv",
        )
else:
    st.info("왼쪽 사이드바에서 **종목명, 날짜, 분석 건수(10~100건)**를 선택한 뒤 **[공포·탐욕 지수 분석 실행]** 버튼을 눌러주세요.")
