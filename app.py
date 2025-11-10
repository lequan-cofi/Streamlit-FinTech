# Streamlit FinTech Demo: AI Gợi ý tiết kiệm & đầu tư nhỏ lẻ (MoMo-inspired)
# ---------------------------------------------------------------
# BẢN MỞ RỘNG: thêm lựa chọn mô hình dự báo Linear Regression / Prophet / ARIMA
# Tính năng chính:
# 1) Import lịch sử giao dịch hoặc tạo dữ liệu mẫu
# 2) Phân tích thu/chi theo tháng, vẽ biểu đồ
# 3) Dự báo tháng tới bằng mô hình bạn chọn
# 4) Gợi ý tỷ lệ tiết kiệm (mặc định 5%, tự động đề xuất theo hành vi)
# 5) Mô phỏng tăng trưởng quỹ 6–12–24 tháng (điều chỉnh được)
# 6) Xuất bảng kế hoạch tiết kiệm (CSV)
# ---------------------------------------------------------------

import io
import numpy as np
import pandas as pd
import streamlit as st
from datetime import datetime

# === Optional libs ===
try:
    from sklearn.linear_model import LinearRegression
    SKLEARN_OK = True
except Exception:
    SKLEARN_OK = False

try:
    # Prophet v1.x
    from prophet import Prophet  # type: ignore
    PROPHET_OK = True
except Exception:
    try:
        # fbprophet (fallback tên cũ)
        from fbprophet import Prophet  # type: ignore
        PROPHET_OK = True
    except Exception:
        PROPHET_OK = False

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    import warnings as _warnings
    _warnings.filterwarnings("ignore")
    ARIMA_OK = True
except Exception:
    ARIMA_OK = False

st.set_page_config(page_title="FinTech Savings Advisor Demo", page_icon="💡", layout="wide")
st.title("💡 FinTech Demo – AI gợi ý tiết kiệm & đầu tư nhỏ lẻ")
st.caption("Mô phỏng Personal Finance Management theo phong cách MoMo • Linear/Prophet/ARIMA")

# -------------------------
# 1) INPUT DATA
# -------------------------
with st.sidebar:
    st.header("⚙️ Cấu hình & Dữ liệu")
    st.markdown("""**Tải dữ liệu giao dịch (.csv)** – cột bắt buộc: `date, amount, category`

- `date`: YYYY-MM-DD
- `amount`: dương = thu nhập, âm = chi tiêu
- `category`: ví dụ: Salary, Food, Bills, Shopping…""")
    user_file = st.file_uploader("Chọn file CSV", type=["csv"])

    def make_sample(n_months: int = 9, seed: int = 42) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        today = pd.Timestamp.today().normalize()
        start = (today - pd.DateOffset(months=n_months-1)).replace(day=1)
        rows = []
        cats_income = ["Salary", "Bonus"]
        cats_expense = ["Food", "Bills", "Transport", "Shopping", "Entertainment"]
        for i in range(n_months):
            month = start + pd.DateOffset(months=i)
            # Income (1-2 records)
            salary = rng.normal(15_000_000, 500_000)
            rows.append({"date": month + pd.DateOffset(days=1), "amount": round(salary, 0), "category": rng.choice(cats_income)})
            if rng.random() < 0.25:
                bonus = abs(rng.normal(3_000_000, 700_000))
                rows.append({"date": month + pd.DateOffset(days=2), "amount": round(bonus, 0), "category": "Bonus"})
            # Expenses (15-40 records/month)
            n = rng.integers(15, 41)
            for _ in range(n):
                amt = -abs(rng.normal(300_000, 200_000))
                day = int(min(max(1, rng.integers(1, 28)), 28))
                rows.append({"date": month + pd.DateOffset(days=day), "amount": round(amt, 0), "category": rng.choice(cats_expense)})
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"]).dt.date
        return df

    use_sample = st.toggle("✨ Dùng dữ liệu mẫu (nếu chưa có CSV)", value=True)
    sample_months = st.slider("Số tháng dữ liệu mẫu", 6, 24, 12)

if user_file is not None:
    df_raw = pd.read_csv(user_file)
else:
    if use_sample:
        df_raw = make_sample(sample_months)
    else:
        st.warning("Chưa có dữ liệu. Hãy tải CSV hoặc bật dữ liệu mẫu ở sidebar.")
        st.stop()

# Chuẩn hóa
required_cols = {"date", "amount", "category"}
if not required_cols.issubset(set(df_raw.columns)):
    st.error(f"Thiếu cột bắt buộc. Cần có: {required_cols}")
    st.stop()

# Ensure types
try:
    df = df_raw.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp()
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)
    df["category"] = df["category"].astype(str)
except Exception as e:
    st.error(f"Lỗi xử lý dữ liệu: {e}")
    st.stop()

# -------------------------
# 2) AGG THEO THÁNG
# -------------------------
monthly = (
    df.groupby("date")
      .agg(total_income=("amount", lambda s: s[s>0].sum()),
           total_expense=("amount", lambda s: -s[s<0].sum()))
      .reset_index()
)
monthly["net_saving"] = monthly["total_income"] - monthly["total_expense"]

# -------------------------
# 3) BIỂU ĐỒ
# -------------------------
st.subheader("📊 Tổng quan thu/chi theo tháng")
col1, col2 = st.columns(2)
with col1:
    st.dataframe(monthly, use_container_width=True)
with col2:
    st.line_chart(monthly.set_index("date")[ ["total_income", "total_expense", "net_saving"] ])

with st.expander("ℹ️ Giải thích các chỉ số"):
    st.markdown("""
    **Các chỉ số được hiển thị:**
    
    - **total_income (Tổng thu nhập)**: Tổng số tiền thu được trong tháng (tất cả giao dịch có số tiền dương)
      - Bao gồm: lương, thưởng, thu nhập phụ, v.v.
    
    - **total_expense (Tổng chi tiêu)**: Tổng số tiền chi ra trong tháng (tất cả giao dịch có số tiền âm, được chuyển thành số dương)
      - Bao gồm: ăn uống, hóa đơn, mua sắm, giải trí, v.v.
    
    - **net_saving (Tiết kiệm ròng)**: Số tiền còn lại sau khi trừ chi tiêu khỏi thu nhập
      - Công thức: `net_saving = total_income - total_expense`
      - Nếu dương: bạn đang tiết kiệm được tiền
      - Nếu âm: bạn đang chi tiêu nhiều hơn thu nhập (cần điều chỉnh)
    
    **Biểu đồ đường:**
    - Hiển thị xu hướng thay đổi của 3 chỉ số theo thời gian
    - Giúp nhận biết: thu nhập có ổn định không, chi tiêu có tăng/giảm, có tháng nào tiết kiệm âm không
    """)

# -------------------------
# 4) ML DỰ ĐOÁN THU/CHI THÁNG TỚI – CHỌN MÔ HÌNH
# -------------------------
st.subheader("🤖 Dự đoán tháng tới (Linear / Prophet / ARIMA)")

model_opts = ["Linear Regression"]
if PROPHET_OK:
    model_opts.append("Prophet")
if ARIMA_OK:
    model_opts.append("ARIMA (SARIMAX)")
model_choice = st.selectbox("Mô hình dự báo", model_opts, index=0)

if "Prophet" not in model_opts:
    st.caption("⚠️ Chưa cài đặt Prophet. Cài: `pip install prophet` (hoặc `pip install fbprophet`) và khởi động lại.")
if "ARIMA (SARIMAX)" not in model_opts:
    st.caption("⚠️ Chưa cài đặt statsmodels. Cài: `pip install statsmodels`.")

# Giải thích về các mô hình
with st.expander("📚 Giải thích chi tiết về các mô hình dự báo"):
    st.markdown("""
    ### 1. Linear Regression (Hồi quy tuyến tính)
    **Cách hoạt động:**
    - Mô hình đơn giản nhất, giả định xu hướng tuyến tính theo thời gian
    - Sử dụng phương trình: `y = a*x + b` với x là thời gian, y là giá trị dự báo
    - Phù hợp khi dữ liệu có xu hướng tăng/giảm ổn định, không có biến động mạnh
    
    **Ưu điểm:**
    - Nhanh, dễ hiểu, không cần nhiều dữ liệu (tối thiểu 3 điểm)
    - Phù hợp cho dự báo ngắn hạn với xu hướng rõ ràng
    
    **Nhược điểm:**
    - Không xử lý được tính mùa vụ (seasonality)
    - Không phù hợp với dữ liệu có biến động lớn hoặc không tuyến tính
    
    ---
    
    ### 2. Prophet (Facebook Prophet)
    **Cách hoạt động:**
    - Mô hình dự báo chuỗi thời gian do Facebook phát triển
    - Tự động phát hiện xu hướng (trend), tính mùa vụ (seasonality), và ngày lễ
    - Sử dụng mô hình cộng tính: `y(t) = g(t) + s(t) + h(t) + ε(t)`
      - `g(t)`: xu hướng
      - `s(t)`: tính mùa vụ (năm, tháng)
      - `h(t)`: ngày lễ/đặc biệt
      - `ε(t)`: nhiễu ngẫu nhiên
    
    **Ưu điểm:**
    - Xử lý tốt tính mùa vụ (ví dụ: chi tiêu tăng vào cuối năm)
    - Tự động điều chỉnh với outliers và missing data
    - Cung cấp dải tin cậy (confidence interval)
    - Phù hợp cho dữ liệu có tính mùa vụ rõ ràng
    
    **Nhược điểm:**
    - Cần nhiều dữ liệu hơn (tối thiểu 6 điểm, khuyến nghị 12+)
    - Chậm hơn Linear Regression
    - Có thể overfit với dữ liệu nhỏ
    
    ---
    
    ### 3. ARIMA/SARIMAX (AutoRegressive Integrated Moving Average)
    **Cách hoạt động:**
    - Mô hình thống kê cổ điển cho chuỗi thời gian
    - SARIMAX = ARIMA + Seasonal (mùa vụ) + eXogenous (biến ngoại sinh)
    - Tham số: `(p,d,q)(P,D,Q,s)`
      - `p, d, q`: AR, I, MA cho phần không mùa vụ
      - `P, D, Q`: AR, I, MA cho phần mùa vụ
      - `s`: chu kỳ mùa vụ (12 tháng trong trường hợp này)
    
    **Ưu điểm:**
    - Xử lý tốt cả xu hướng và tính mùa vụ
    - Có cơ sở lý thuyết vững chắc
    - Phù hợp cho dữ liệu tài chính có tính chu kỳ
    
    **Nhược điểm:**
    - Cần nhiều dữ liệu (tối thiểu 6-12 điểm)
    - Phức tạp hơn, khó tối ưu tham số
    - Có thể chậm với dữ liệu lớn
    
    ---
    
    **Khuyến nghị lựa chọn:**
    - **Dữ liệu < 6 tháng**: Dùng Linear Regression
    - **Dữ liệu 6-12 tháng, có tính mùa vụ**: Dùng Prophet
    - **Dữ liệu > 12 tháng, cần độ chính xác cao**: Dùng ARIMA/SARIMAX
    """)

# === Hàm dự báo 1-step ===

def _linear_next(series: pd.Series) -> float:
    if len(series) < 3 or not SKLEARN_OK:
        return float(series.tail(3).mean()) if len(series) >= 1 else 0.0
    X = np.arange(len(series)).reshape(-1,1)
    y = series.values
    model = LinearRegression().fit(X, y)
    next_x = np.array([[len(series)]])
    return float(model.predict(next_x)[0])


def _prophet_next(series: pd.Series) -> float:
    if not PROPHET_OK:
        return _linear_next(series)
    # Convert index to DatetimeIndex if it's PeriodIndex, otherwise use as is
    if isinstance(series.index, pd.PeriodIndex):
        index_dt = series.index.to_timestamp()
    else:
        index_dt = pd.to_datetime(series.index)
    dfp = pd.DataFrame({"ds": index_dt, "y": series.values})
    # Prophet cần >= 2 điểm, tốt nhất >= 6
    if len(dfp) < 6:
        return _linear_next(series)
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    m.fit(dfp)
    future = m.make_future_dataframe(periods=1, freq="MS")  # tháng kế tiếp (Month Start)
    forecast = m.predict(future)
    return float(forecast.tail(1)["yhat"].values[0])


def _arima_next(series: pd.Series) -> float:
    if not ARIMA_OK:
        return _linear_next(series)
    if len(series) < 6:
        return _linear_next(series)
    
    # Đảm bảo series là 1D array và không có NaN/Inf
    series_clean = series.copy()
    series_clean = series_clean.replace([np.inf, -np.inf], np.nan)
    # Sử dụng ffill() và bfill() thay vì fillna(method=...) cho pandas mới hơn
    try:
        series_clean = series_clean.fillna(method="ffill").fillna(method="bfill")
    except TypeError:
        series_clean = series_clean.ffill().bfill()
    
    # Nếu vẫn còn NaN hoặc rỗng, dùng linear
    if series_clean.isna().any() or len(series_clean) < 6:
        return _linear_next(series)
    
    # Đảm bảo series là numpy array 1D
    try:
        values = series_clean.values
        if values.ndim == 0:
            return float(values)
        if values.ndim > 1:
            values = values.flatten()
        
        # Tạo lại series với values đã clean, đảm bảo index là DatetimeIndex
        if not isinstance(series_clean.index, pd.DatetimeIndex):
            # Tạo index mới nếu cần
            try:
                start_date = pd.to_datetime(series_clean.index[0])
                dates = pd.date_range(start=start_date, periods=len(series_clean), freq='MS')
            except:
                # Nếu không thể tạo index, dùng range index
                dates = pd.date_range(start='2020-01-01', periods=len(series_clean), freq='MS')
            series_clean = pd.Series(values, index=dates)
        else:
            series_clean = pd.Series(values, index=series_clean.index)
        
        # Đảm bảo series không rỗng và có đủ dữ liệu
        if len(series_clean) < 6:
            return _linear_next(series)
        
        # SARIMAX đơn giản có yếu tố mùa vụ 12 tháng
        # Nếu dữ liệu < 12 tháng, không dùng seasonal
        if len(series_clean) < 12:
            model = SARIMAX(series_clean, order=(1,1,1), enforce_stationarity=False, enforce_invertibility=False)
        else:
            model = SARIMAX(series_clean, order=(1,1,1), seasonal_order=(1,1,1,12), enforce_stationarity=False, enforce_invertibility=False)
        
        res = model.fit(disp=False, maxiter=50)
        pred = res.get_forecast(steps=1)
        pred_mean = pred.predicted_mean
        
        # Đảm bảo pred_mean là scalar hoặc có thể lấy giá trị
        if isinstance(pred_mean, pd.Series):
            return float(pred_mean.iloc[-1])
        elif hasattr(pred_mean, 'values'):
            vals = pred_mean.values
            if vals.ndim == 0:
                return float(vals)
            else:
                return float(vals[-1] if len(vals) > 0 else vals[0])
        else:
            return float(pred_mean)
    except Exception as e:
        # Nếu có lỗi, fallback về linear regression
        return _linear_next(series)


def forecast_next(series_m: pd.Series, method: str) -> float:
    # series_m: indexed by month (PeriodIndex or Timestamp at month start)
    series_m = series_m.copy()
    if not isinstance(series_m.index, (pd.DatetimeIndex, pd.PeriodIndex)):
        series_m.index = pd.to_datetime(series_m.index)
    if isinstance(series_m.index, pd.PeriodIndex):
        series_m.index = series_m.index.to_timestamp()
    series_m = series_m.asfreq("MS")  # bảo đảm tần suất tháng
    # Sử dụng ffill() thay vì fillna(method="ffill") cho pandas mới hơn
    try:
        series_m = series_m.fillna(method="ffill")
    except TypeError:
        series_m = series_m.ffill()

    if method == "Linear Regression":
        return _linear_next(series_m)
    elif method == "Prophet":
        return _prophet_next(series_m)
    elif method.startswith("ARIMA"):
        return _arima_next(series_m)
    else:
        return _linear_next(series_m)

pred_income = forecast_next(monthly.set_index("date")["total_income"], model_choice) if not monthly.empty else 0.0
pred_expense = forecast_next(monthly.set_index("date")["total_expense"], model_choice) if not monthly.empty else 0.0
pred_net = max(pred_income - pred_expense, 0.0)

c1, c2, c3 = st.columns(3)
c1.metric("Dự đoán Thu nhập", f"{pred_income:,.0f} đ")
c2.metric("Dự đoán Chi tiêu", f"{pred_expense:,.0f} đ")
c3.metric("Dự đoán Khả dụng", f"{pred_net:,.0f} đ")

with st.expander("ℹ️ Giải thích các chỉ số dự đoán"):
    st.markdown(f"""
    **Các chỉ số dự đoán cho tháng tới:**
    
    - **Dự đoán Thu nhập**: Số tiền thu nhập dự kiến cho tháng tiếp theo
      - Dựa trên lịch sử thu nhập và mô hình **{model_choice}**
      - Giá trị: **{pred_income:,.0f} đ**
      - Lưu ý: Đây là ước tính, có thể thay đổi tùy vào tình hình thực tế
    
    - **Dự đoán Chi tiêu**: Số tiền chi tiêu dự kiến cho tháng tiếp theo
      - Dựa trên lịch sử chi tiêu và mô hình **{model_choice}**
      - Giá trị: **{pred_expense:,.0f} đ**
      - Lưu ý: Có thể điều chỉnh bằng cách kiểm soát chi tiêu
    
    - **Dự đoán Khả dụng**: Số tiền còn lại sau khi trừ chi tiêu dự kiến
      - Công thức: `Khả dụng = Thu nhập dự đoán - Chi tiêu dự đoán`
      - Giá trị: **{pred_net:,.0f} đ**
      - Đây là số tiền bạn có thể tiết kiệm hoặc đầu tư trong tháng tới
    
    **Độ chính xác:**
    - Dự báo càng chính xác khi có nhiều dữ liệu lịch sử (khuyến nghị ≥ 12 tháng)
    - Mô hình Prophet và ARIMA thường chính xác hơn Linear Regression với dữ liệu có tính mùa vụ
    - Các sự kiện đặc biệt (lễ tết, thưởng lớn) có thể làm sai lệch dự báo
    """)

# -------------------------
# 5) GỢI Ý TỶ LỆ TIẾT KIỆM
# -------------------------
st.subheader("💡 Gợi ý tỷ lệ tiết kiệm")

# Heuristic: base 5% – 25% tuỳ thu/chi & biến động chi tiêu
if len(monthly) >= 3:
    expense_vol = monthly["total_expense"].pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    vol = float(expense_vol.std()) if not expense_vol.empty else 0.0
    income_med = float(monthly["total_income"].median()) if monthly["total_income"].median() > 0 else 1.0
    expense_med = float(monthly["total_expense"].median())
    affordability = max(min((income_med - expense_med) / income_med, 1.0), 0.0)
    suggested_rate = 0.05 + 0.15 * affordability * (1.0 - min(vol, 0.5)/0.5)
else:
    suggested_rate = 0.05

suggested_rate = float(np.clip(suggested_rate, 0.05, 0.25))  # giữa 5% và 25%

col_s1, col_s2 = st.columns(2)
with col_s1:
    st.write(f"**Tỷ lệ gợi ý (AI/Rule):** {suggested_rate*100:.1f}%")
with col_s2:
    user_rate = st.slider("Điều chỉnh tỷ lệ tiết kiệm (% theo thu nhập)", 1, 30, int(round(suggested_rate*100))) / 100.0

with st.expander("ℹ️ Giải thích về tỷ lệ tiết kiệm"):
    st.markdown(f"""
    **Tỷ lệ tiết kiệm là gì?**
    - Tỷ lệ phần trăm thu nhập bạn dành cho tiết kiệm/đầu tư mỗi tháng
    - Công thức: `Số tiền tiết kiệm = Thu nhập × Tỷ lệ tiết kiệm`
    
    **Tỷ lệ gợi ý ({suggested_rate*100:.1f}%) được tính như thế nào?**
    Hệ thống sử dụng thuật toán AI/Rule-based để đề xuất tỷ lệ dựa trên:
    
    1. **Khả năng chi trả (Affordability)**: 
       - Tỷ lệ = `(Thu nhập trung bình - Chi tiêu trung bình) / Thu nhập trung bình`
       - Nếu bạn có nhiều tiền dư sau khi chi tiêu → tỷ lệ tiết kiệm cao hơn
    
    2. **Độ biến động chi tiêu (Volatility)**:
       - Đo lường sự thay đổi của chi tiêu theo thời gian
       - Chi tiêu ổn định → tỷ lệ tiết kiệm cao hơn
       - Chi tiêu biến động nhiều → tỷ lệ tiết kiệm thấp hơn (để dự phòng)
    
    3. **Công thức tổng hợp**:
       ```
       Tỷ lệ = 5% + 15% × Affordability × (1 - Volatility/0.5)
       ```
       - Tối thiểu: 5%
       - Tối đa: 25%
    
    **Khuyến nghị chung:**
    - **Người mới bắt đầu**: 5-10% thu nhập
    - **Người có kinh nghiệm**: 15-20% thu nhập
    - **Người muốn nghỉ hưu sớm**: 25-50% thu nhập
    
    **Lưu ý:**
    - Tỷ lệ này chỉ là gợi ý, bạn có thể điều chỉnh theo tình hình thực tế
    - Quan trọng là bắt đầu tiết kiệm, dù chỉ 1-2% cũng tốt hơn không có gì
    - Tăng dần tỷ lệ theo thời gian khi thu nhập tăng hoặc chi tiêu giảm
    """)

# -------------------------
# 6) MÔ PHỎNG TĂNG TRƯỞNG QUỸ
# -------------------------
st.subheader("📈 Mô phỏng tăng trưởng quỹ tiết kiệm")
col_p1, col_p2, col_p3, col_p4 = st.columns(4)
with col_p1:
    start_balance = st.number_input("Số dư hiện tại (đ)", min_value=0.0, value=float(max(0, monthly["net_saving"].sum() * 0.2)))
with col_p2:
    months = st.selectbox("Kỳ hạn (tháng)", [6, 12, 18, 24], index=1)
with col_p3:
    apy = st.number_input("Lãi suất năm (APY, %)", min_value=0.0, max_value=30.0, value=5.0, step=0.5)
with col_p4:
    inflation = st.number_input("Lạm phát năm (%)", min_value=0.0, max_value=20.0, value=3.0, step=0.5)

monthly_rate = (1 + apy/100) ** (1/12) - 1
inflation_rate_m = (1 + inflation/100) ** (1/12) - 1

# Dòng tiền đóng góp mỗi tháng: user_rate * thu nhập dự đoán (hoặc median)
est_income_for_plan = pred_income if pred_income > 0 else float(max(monthly["total_income"].median(), 0))
monthly_contribution = est_income_for_plan * user_rate

plan_rows = []
balance = start_balance
real_balance = start_balance
for m in range(1, months+1):
    # nộp tiền đầu kỳ
    balance += monthly_contribution
    real_balance += monthly_contribution
    # lãi cuối kỳ
    balance *= (1 + monthly_rate)
    # điều chỉnh theo lạm phát để ra sức mua thực
    real_balance = real_balance * (1 + monthly_rate) / (1 + inflation_rate_m)
    plan_rows.append({
        "month": m,
        "contribution": round(monthly_contribution, 0),
        "balance_nominal": round(balance, 0),
        "balance_real": round(real_balance, 0)
    })

plan_df = pd.DataFrame(plan_rows)

cA, cB = st.columns(2)
with cA:
    st.dataframe(plan_df, use_container_width=True)
with cB:
    st.line_chart(plan_df.set_index("month")[ ["balance_nominal", "balance_real"] ])

st.info(
    f"""**Kết quả sau {months} tháng**: Tổng tiền danh nghĩa ≈ **{plan_df['balance_nominal'].iloc[-1]:,.0f} đ**,
    Sức mua thực (đã trừ lạm phát) ≈ **{plan_df['balance_real'].iloc[-1]:,.0f} đ**.

Đóng góp hàng tháng ≈ **{monthly_contribution:,.0f} đ** với tỷ lệ tiết kiệm **{user_rate*100:.1f}%**."""
)

with st.expander("ℹ️ Giải thích về mô phỏng tăng trưởng quỹ"):
    st.markdown(f"""
    **Các chỉ số trong bảng mô phỏng:**
    
    - **month (Tháng)**: Thứ tự tháng trong kế hoạch (1, 2, 3, ...)
    
    - **contribution (Đóng góp)**: Số tiền bạn gửi vào quỹ tiết kiệm mỗi tháng
      - Giá trị: **{monthly_contribution:,.0f} đ/tháng**
      - Tính từ: `Thu nhập dự đoán × Tỷ lệ tiết kiệm`
    
    - **balance_nominal (Số dư danh nghĩa)**: Tổng số tiền trong tài khoản tính theo giá trị danh nghĩa
      - Bao gồm: Số dư ban đầu + Đóng góp hàng tháng + Lãi suất
      - Sau {months} tháng: **{plan_df['balance_nominal'].iloc[-1]:,.0f} đ**
      - Đây là số tiền thực tế bạn sẽ có trong tài khoản
    
    - **balance_real (Sức mua thực)**: Giá trị thực tế của số tiền sau khi điều chỉnh lạm phát
      - Công thức: `Số dư danh nghĩa / (1 + lạm phát)^tháng`
      - Sau {months} tháng: **{plan_df['balance_real'].iloc[-1]:,.0f} đ**
      - Đây là sức mua thực tế của số tiền (ví dụ: với lạm phát 3%, 100 triệu sau 1 năm chỉ mua được như 97 triệu hiện tại)
    
    **Các tham số:**
    
    - **Số dư hiện tại**: Số tiền bạn đã có sẵn trong tài khoản tiết kiệm
      - Giá trị mặc định: 20% tổng tiết kiệm ròng lịch sử
    
    - **Kỳ hạn (tháng)**: Thời gian bạn muốn mô phỏng (6, 12, 18, hoặc 24 tháng)
      - Bạn đang chọn: **{months} tháng**
    
    - **Lãi suất năm (APY - Annual Percentage Yield)**: Lãi suất tiết kiệm/đầu tư hàng năm
      - Giá trị hiện tại: **{apy:.1f}%**
      - Lãi suất tháng = `(1 + APY)^(1/12) - 1`
      - Ví dụ: APY 5% → lãi suất tháng ≈ 0.41%
      - Lưu ý: Lãi suất thực tế có thể thay đổi tùy vào sản phẩm tài chính
    
    - **Lạm phát năm (%)**: Tỷ lệ tăng giá trung bình hàng năm
      - Giá trị hiện tại: **{inflation:.1f}%**
      - Lạm phát tháng = `(1 + Lạm phát năm)^(1/12) - 1`
      - Ví dụ: Lạm phát 3% → lạm phát tháng ≈ 0.25%
      - Lưu ý: Lạm phát làm giảm sức mua của tiền theo thời gian
    
    **Cách tính:**
    1. Đầu mỗi tháng: Nộp tiền đóng góp vào quỹ
    2. Cuối mỗi tháng: Tính lãi suất trên tổng số dư
    3. Điều chỉnh lạm phát: Tính sức mua thực tế
    
    **Khuyến nghị:**
    - Nếu lãi suất < lạm phát: Sức mua thực giảm → cần tìm kênh đầu tư có lãi suất cao hơn
    - Nếu lãi suất > lạm phát: Sức mua thực tăng → tiết kiệm hiệu quả
    - Mục tiêu: Tìm kênh đầu tư có lãi suất cao hơn lạm phát ít nhất 2-3%
    """)

# -------------------------
# 7) PHÂN BỔ 50/30/20 & KHUYẾN NGHỊ
# -------------------------
st.subheader("🧭 Khuyến nghị phân bổ 50/30/20")
if not monthly.empty:
    ref_income = est_income_for_plan if est_income_for_plan>0 else float(monthly["total_income"].median())
    need = 0.5 * ref_income
    want = 0.3 * ref_income
    save = 0.2 * ref_income
    st.write(
        f"""Với thu nhập tham chiếu **{ref_income:,.0f} đ/tháng**, gợi ý: 
- **Nhu cầu thiết yếu (50%)**: ~ {need:,.0f} đ
- **Mong muốn (30%)**: ~ {want:,.0f} đ
- **Tiết kiệm/Đầu tư (20%)**: ~ {save:,.0f} đ
(Bạn đang chọn tỷ lệ tiết kiệm **{user_rate*100:.1f}%**)"""
    )
    
    with st.expander("ℹ️ Giải thích về phương pháp 50/30/20"):
        st.markdown(f"""
        **Phương pháp 50/30/20 là gì?**
        Đây là quy tắc phân bổ ngân sách phổ biến do Elizabeth Warren đề xuất, giúp quản lý tài chính cá nhân hiệu quả.
        
        **Cách phân bổ:**
        
        1. **50% - Nhu cầu thiết yếu (Needs)**: 
           - Số tiền: **{need:,.0f} đ/tháng**
           - Bao gồm: Nhà ở (tiền thuê/thế chấp), ăn uống cơ bản, hóa đơn (điện, nước, internet), bảo hiểm, y tế, giáo dục cơ bản, phương tiện đi lại cần thiết
           - Đây là những khoản chi tiêu bắt buộc, không thể tránh được
        
        2. **30% - Mong muốn (Wants)**:
           - Số tiền: **{want:,.0f} đ/tháng**
           - Bao gồm: Ăn uống ngoài, giải trí, mua sắm không cần thiết, du lịch, sở thích, quần áo thời trang, điện thoại/đồ công nghệ mới
           - Đây là những khoản chi tiêu có thể linh hoạt, có thể cắt giảm khi cần
        
        3. **20% - Tiết kiệm/Đầu tư (Savings & Investments)**:
           - Số tiền: **{save:,.0f} đ/tháng**
           - Bao gồm: Tiết kiệm khẩn cấp, đầu tư (chứng khoán, quỹ, bất động sản), trả nợ (nếu có), quỹ hưu trí
           - Đây là khoản quan trọng nhất để xây dựng tài chính vững chắc
        
        **So sánh với tỷ lệ bạn đang chọn:**
        - Bạn đang chọn tiết kiệm **{user_rate*100:.1f}%** = **{ref_income * user_rate:,.0f} đ/tháng**
        - Khuyến nghị 50/30/20: Tiết kiệm **20%** = **{save:,.0f} đ/tháng**
        - {"✅ Bạn đang tiết kiệm nhiều hơn khuyến nghị - rất tốt!" if user_rate >= 0.2 else "⚠️ Bạn đang tiết kiệm ít hơn khuyến nghị - nên tăng dần tỷ lệ"}
        
        **Lưu ý:**
        - Đây là quy tắc chung, có thể điều chỉnh theo hoàn cảnh cá nhân
        - Nếu thu nhập thấp: Có thể cần dành >50% cho nhu cầu thiết yếu
        - Nếu thu nhập cao: Có thể tăng tỷ lệ tiết kiệm lên 30-40%
        - Quan trọng là bắt đầu tiết kiệm, dù chỉ 10-15% cũng tốt hơn không có gì
        
        **Cách áp dụng:**
        1. Tính tổng thu nhập hàng tháng
        2. Chia theo tỷ lệ 50/30/20
        3. Lập ngân sách chi tiết cho từng nhóm
        4. Theo dõi và điều chỉnh hàng tháng
        5. Ưu tiên đảm bảo khoản tiết kiệm 20% trước, sau đó mới chi cho mong muốn
        """)

# -------------------------
# 8) XUẤT KẾ HOẠCH CSV
# -------------------------
buf = io.StringIO()
plan_df.to_csv(buf, index=False)
st.download_button(
    "⬇️ Tải kế hoạch tiết kiệm (CSV)",
    data=buf.getvalue(),
    file_name=f"savings_plan_{months}m.csv",
    mime="text/csv",
)

st.caption(
    """Gợi ý học thuật: mở rộng bằng dự báo nhiều bước (6–12m) cho cả Thu/Chi, kèm dải tin cậy (Prophet).
Thêm phân nhóm chi tiêu (KMeans) & scoreboard rủi ro để điều chỉnh tỷ lệ tiết kiệm động."""
)
