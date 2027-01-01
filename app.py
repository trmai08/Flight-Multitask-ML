"""Giao diện dự đoán đồng thời ba nhiệm vụ từ các Pipeline đã lưu."""
import json
import math
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
FEATURES = ["airline", "source_city", "destination_city", "departure_time", "stops", "class", "days_left"]
VI = {"zero": "Bay thẳng", "one": "1 điểm quá cảnh", "two_or_more": "Từ 2 điểm quá cảnh",
      "Economy": "Phổ thông", "Business": "Thương gia",
      "Cheap": "Rẻ", "Medium": "Trung bình", "Expensive": "Đắt",
      "Early_Morning": "Sáng sớm", "Morning": "Buổi sáng", "Afternoon": "Buổi chiều",
      "Evening": "Buổi tối", "Night": "Ban đêm", "Late_Night": "Đêm khuya"}


@st.cache_resource
def load_models(version=None):
    """Nạp ba Pipeline và metadata, không huấn luyện trong ứng dụng."""
    directory = ROOT / "models"
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    models = {task: joblib.load(directory / f"{task}_model.joblib")
              for task in ("price", "duration", "category")}
    return models, metadata


def validate_input(values, metadata):
    """Kiểm tra bảy trường và hỗ trợ của tổ hợp trong dữ liệu Train."""
    missing = set(FEATURES) - set(values)
    if missing:
        raise ValueError("Thiếu thông tin đầu vào.")
    for feature in FEATURES[:-1]:
        if values[feature] not in metadata["classes"][feature]:
            raise ValueError("Giá trị lựa chọn không hợp lệ.")
    if values["source_city"] == values["destination_city"]:
        raise ValueError("Thành phố đi và đến phải khác nhau.")
    days = values["days_left"]
    if isinstance(days, bool) or not isinstance(days, (int, float)) or not math.isfinite(days) or int(days) != days or not metadata["days_left"][0] <= days <= metadata["days_left"][1]:
        raise ValueError("Số ngày đặt trước nằm ngoài phạm vi dữ liệu.")
    count = next((x["count"] for x in metadata["support"]
                  if all(x[k] == values[k] for k in ("airline", "source_city", "destination_city", "class"))), 0)
    return count


def predict_all(values, models, metadata):
    """Một mẫu đầu vào cho ba mô hình độc lập."""
    support = validate_input(values, metadata)
    frame = pd.DataFrame([values], columns=FEATURES)
    price = float(models["price"].predict(frame)[0])
    duration = float(models["duration"].predict(frame)[0])
    category = str(models["category"].predict(frame)[0])
    classifier = models["category"]
    probabilities = dict(zip(classifier.classes_.tolist(), classifier.predict_proba(frame)[0].tolist()))
    threshold = metadata["thresholds"]
    group = next((x for x in threshold["groups"] if all(x[k] == values[k]
                  for k in ("source_city", "destination_city", "class"))), None)
    bounds = [group["low"], group["high"]] if group else threshold["classes"].get(values["class"], threshold["global"])
    indirect = "Cheap" if price < bounds[0] else "Expensive" if price > bounds[1] else "Medium"
    detail_support = sum(item["count"] for item in metadata.get("support_detail", [])
                         if all(item[key] == values[key] for key in
                                ("airline", "source_city", "destination_city", "class", "stops", "departure_time")))
    return {"price": price, "duration": duration, "category": category, "probabilities": probabilities,
            "thresholds": bounds, "indirect": indirect, "support": support, "detail_support": detail_support}


def supported_options(records, field, selected):
    """Các giá trị xuất hiện trong Train với điều kiện đã chọn."""
    counts = {}
    for row in records:
        if all(row[k] == v for k, v in selected.items()):
            counts[row[field]] = counts.get(row[field], 0) + row["count"]
    return sorted(counts, key=lambda key: (-counts[key], key))


def main():
    st.set_page_config(page_title="Flight Intelligence", layout="wide")
    st.markdown("""<style>
    .block-container {max-width: 1200px; padding-top: 2rem;}
    div[data-testid="stMetric"] {background:#f1f6fc; border:1px solid #dbe8f6;
    border-radius:14px; padding:18px; color:#142c47;}
    div[data-testid="stMetric"] label, div[data-testid="stMetric"] p {color:#284769; white-space:normal;}
    div[data-testid="stMetricValue"] {font-size:clamp(1.35rem,2.3vw,2rem); color:#142c47;}
    </style>""", unsafe_allow_html=True)
    st.title("FLIGHT INTELLIGENCE")
    st.caption("Dự đoán giá vé, thời lượng và mức giá từ dữ liệu lịch sử")
    try:
        paths = [ROOT / "models" / name for name in ("metadata.json", "price_model.joblib", "duration_model.joblib", "category_model.joblib")]
        version = tuple(path.stat().st_mtime_ns for path in paths)
        models, metadata = load_models(version)
        if st.session_state.get("artifact_version") != version:
            st.session_state.pop("flight_values", None)
            st.session_state.pop("flight_result", None)
            st.session_state["artifact_version"] = version
    except (OSError, ValueError, KeyError):
        st.error("Chưa thể tải mô hình. Hãy chạy quá trình huấn luyện trước.")
        return
    tabs = st.tabs(["Dự đoán chuyến bay", "So sánh hãng", "Ngày đặt vé", "Thông tin mô hình"])
    with tabs[0]:
        records = metadata.get("support_detail", [])
        if not records:
            st.error("Thiếu thống kê hỗ trợ chi tiết. Hãy huấn luyện lại mô hình.")
            return
        st.subheader("Thông tin chuyến bay")
        st.caption("Số điểm quá cảnh tùy thuộc vào tuyến bay, hãng và hạng vé trong dữ liệu huấn luyện.")
        a, b = st.columns(2)
        with a:
            source = st.selectbox("Thành phố đi", supported_options(records, "source_city", {}))
            destination = st.selectbox("Thành phố đến", supported_options(records, "destination_city", {"source_city": source}))
            airline = st.selectbox("Hãng hàng không", supported_options(records, "airline", {"source_city": source, "destination_city": destination}), format_func=lambda x: x.replace("_", " "))
        with b:
            base = {"source_city": source, "destination_city": destination, "airline": airline}
            cabin = st.selectbox("Hạng vé", supported_options(records, "class", base), format_func=lambda x: VI.get(x, x))
            base["class"] = cabin
            stops = st.selectbox("Số điểm quá cảnh", supported_options(records, "stops", base),
                                 format_func=lambda x: VI.get(x, x),
                                 help="Chỉ hiển thị các lựa chọn có trong dữ liệu huấn luyện với tuyến, hãng và hạng vé đã chọn.")
            base["stops"] = stops
            departure = st.selectbox("Khung giờ khởi hành", supported_options(records, "departure_time", base), format_func=lambda x: VI.get(x, x))
        days = st.slider("Số ngày đặt trước", metadata["days_left"][0], metadata["days_left"][1], min(20, metadata["days_left"][1]))
        values = dict(airline=airline, source_city=source, destination_city=destination,
                      departure_time=departure, stops=stops, days_left=days, **{"class": cabin})
        if st.button("DỰ ĐOÁN CHUYẾN BAY", type="primary"):
            try:
                result = predict_all(values, models, metadata)
                st.session_state["flight_values"] = values
                st.session_state["flight_result"] = result
            except (ValueError, TypeError):
                st.session_state.pop("flight_values", None)
                st.session_state.pop("flight_result", None)
                st.error("Không thể dự đoán với thông tin đã chọn.")
        saved_values = st.session_state.get("flight_values")
        result = st.session_state.get("flight_result")
        if result and saved_values != values:
            st.warning("Thông tin đã thay đổi. Nhấn dự đoán để cập nhật kết quả.")
        if result and saved_values == values:
            if result["support"] < 30:
                st.warning(f"Tổ hợp tuyến và hạng chỉ có {result['support']} mẫu hỗ trợ trong Train.")
            if result["detail_support"] < 10:
                st.warning(f"Điều kiện chi tiết chỉ có {result['detail_support']} mẫu hỗ trợ trong Train.")
            a, b, c = st.columns(3)
            a.metric("Giá vé dự kiến", f"{result['price']:,.0f} INR", help="Ước tính từ dữ liệu lịch sử")
            minutes = round(result["duration"] * 60)
            b.metric("Tổng thời lượng hành trình dự kiến", f"{minutes // 60} giờ {minutes % 60} phút", help="Có thể bao gồm thời gian quá cảnh")
            c.metric("Mức giá tương đối", VI[result["category"]])
            if stops != "zero":
                st.info("Tổng thời lượng có thể bao gồm thời gian chờ nối chuyến. Dự đoán có thể sai lệch nhiều hơn vì thiếu lịch trình quá cảnh chi tiết.")
            st.caption(f"{source} → {destination} · {VI.get(cabin, cabin)} · {airline.replace('_', ' ')}")
            low, high = result["thresholds"]
            st.write(f"Giá tham chiếu: Rẻ dưới {low:,.0f} INR · Trung bình {low:,.0f}–{high:,.0f} INR · Đắt trên {high:,.0f} INR.")
            st.bar_chart(pd.DataFrame({"Xác suất (%)": {VI[k]: 100*v for k, v in result["probabilities"].items()}}), horizontal=True)
            st.caption("Xác suất do mô hình ước tính, chưa được hiệu chỉnh.")
            if result["indirect"] != result["category"]:
                st.info("Mức giá phân loại trực tiếp khác mức suy từ giá dự đoán vì hai mô hình độc lập.")
    current_values = values
    values = st.session_state.get("flight_values")
    # Không dùng lại kết quả cũ như thể thuộc thông tin đang chỉnh sửa.
    if values != current_values:
        values = None
    with tabs[1]:
        if values is None:
            st.info("Hãy dự đoán chuyến bay với thông tin hiện tại trước.")
        else:
            st.caption("Kịch bản từ lần dự đoán gần nhất, không xác nhận hãng đang bán vé.")
            records = metadata.get("support_detail", [])
            rows = []
            for airline in metadata["classes"]["airline"]:
                sample = dict(values, airline=airline)
                detail = sum(r["count"] for r in records if all(r[k] == sample[k] for k in ("airline", "source_city", "destination_city", "class", "stops", "departure_time")))
                if detail >= 10:
                    result = predict_all(sample, models, metadata)
                    rows.append({"Hãng": airline.replace("_", " "), "Giá (INR)": result["price"], "Thời lượng (giờ)": result["duration"], "Mức giá": VI[result["category"]], "Mẫu hỗ trợ": detail})
            if rows:
                order = st.selectbox("Sắp xếp theo", ["Giá (INR)", "Thời lượng (giờ)"])
                table = pd.DataFrame(rows).sort_values(order)
                st.dataframe(table, hide_index=True)
                st.bar_chart(table.set_index("Hãng")[["Giá (INR)"]], horizontal=True)
            else:
                st.info("Chưa có hãng nào có ít nhất 10 mẫu phù hợp chi tiết.")
    with tabs[2]:
        if values is None:
            st.info("Hãy dự đoán chuyến bay với thông tin hiện tại trước.")
        else:
            days_range = list(range(metadata["days_left"][0], metadata["days_left"][1] + 1))
            batch = pd.DataFrame([dict(values, days_left=day) for day in days_range], columns=FEATURES)
            prices = models["price"].predict(batch)
            chart = pd.DataFrame({"Ngày đặt trước": days_range, "Giá dự đoán (INR)": prices}).set_index("Ngày đặt trước")
            st.line_chart(chart)
            milestones = [d for d in (1, 3, 7, 14, 21, 30, values["days_left"]) if d in days_range]
            st.dataframe(chart.loc[sorted(set(milestones))], hide_index=False)
            st.caption("Ước tính từ lịch sử khi giữ các điều kiện khác không đổi, không phải dự báo giá thời gian thực.")
    with tabs[3]:
        st.subheader("Tổng quan mô hình")
        st.write(f"{metadata['sample_sizes']['train']:,} mẫu Train · 7 đặc trưng · 3 thuật toán · 3 nhiệm vụ")
        names = {"price": "Giá vé", "duration": "Thời lượng", "category": "Mức giá"}
        rows = [{"Nhiệm vụ": names[k], "Thuật toán": v["algorithm"], "Cấu hình": v["config"]} for k, v in metadata["models"].items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        path = ROOT / "results" / "model_comparison.csv"
        if path.exists():
            comparison = pd.read_csv(path)
            for task, label in names.items():
                metric = "validation_f1_macro" if task == "category" else "validation_rmse"
                st.write(label + (" · Macro F1 Validation" if task == "category" else " · RMSE Validation"))
                st.dataframe(comparison.loc[comparison.task == task, ["algorithm", "config", metric]], hide_index=True)
        for name, explanation in [("Linear Regression", "Ước lượng tổ hợp tuyến tính bằng bình phương tối thiểu."),
                                  ("KNN", "Dùng giá trị hoặc phiếu của các láng giềng gần."),
                                  ("Decision Tree", "Chia dữ liệu theo điều kiện để dự đoán ở lá."),
                                  ("Nhãn và giới hạn", "Nhãn mức giá được tạo từ phân vị giá Train theo tuyến và hạng; thời lượng có thể bao gồm quá cảnh. Dữ liệu là lịch sử, không phải giá trực tiếp.")]:
            with st.expander(name):
                st.write(explanation)
        for image_name in ("evaluation.png", "tree.png"):
            image_path = ROOT / "results" / "figures" / image_name
            if image_path.exists():
                st.image(str(image_path))


if __name__ == "__main__":
    main()
