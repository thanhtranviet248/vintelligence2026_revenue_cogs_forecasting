# Dự báo Revenue và COGS theo ngày

Dự báo **Revenue** và **COGS** cấp công ty cho từng ngày trong 548 ngày, từ 2023-01-01 đến 2024-07-01, dựa trên lịch sử 2012-07-04 → 2022-12-31 (3.833 ngày).

Toàn bộ pipeline gồm 4 bước chạy tuần tự. Kết quả cuối là file nộp [submission/submission.csv](submission/submission.csv) và một báo cáo HTML tương tác [reports/pipeline_report.html](reports/pipeline_report.html) trình bày mọi bước, từ bài toán đến giới hạn của mô hình.

## Kết quả chính

| Hạng mục | Giá trị |
|---|---|
| Mô hình cuối cho Revenue | `ens_top3`: trung bình của 3 mô hình hybrid (XGBoost, LightGBM, LightGBM bottom-up theo danh mục) |
| Mô hình cuối cho COGS | Dự báo Revenue × dự báo tỷ lệ COGS/Revenue |
| nRMSE trên cross-validation (F1, F2, F4) | 0,252 |
| nRMSE trên hold-out (2021-07-02 → 2022-12-31) | 0,248 |
| MAPE trên hold-out | 19,1% |
| Sai lệch tổng theo tháng trên hold-out (WAPE tháng) | 7,4% |
| Benchmark "lặp lại năm trước" trên hold-out | nRMSE 0,356 |

nRMSE = RMSE ÷ trung bình giá trị thực tế.

## Phương pháp

- **Chỉ dùng thông tin biết trước.** Tầm dự báo dài 548 ngày nên không dùng biến trễ (lag). Cả 34 đặc trưng đều tính được từ lịch: ngày/tuần/tháng, vị trí trong tháng, Tết và ngày lễ, lịch khuyến mãi được chiếu ra tương lai.
- **Mô hình hybrid: mức nền năm × hình dạng trong năm.** Mức nền năm được ngoại suy riêng; mô hình cây học chỉ số hình dạng (doanh thu ÷ mức nền).
- **17 mô hình ứng viên** thuộc 5 nhóm: benchmark, chuỗi thời gian (ETS, SARIMAX, Prophet), ML trực tiếp, hybrid (ridge, LightGBM, XGBoost, CatBoost, MLP, bottom-up theo danh mục) và ensemble.
- **Kiểm định rolling-origin**, mỗi fold dự báo đúng 548 ngày như bài toán thật:

| Fold | Mốc dự báo | Vai trò |
|---|---|---|
| F1 | 2015-12-31 | Chọn mô hình |
| F2 | 2017-06-30 | Chọn mô hình |
| F3 | 2018-12-31 | Chỉ báo cáo (chứa điểm gãy cấu trúc 2019) |
| F4 | 2019-12-31 | Chọn mô hình |
| HOLDOUT | 2021-07-01 | Đánh giá cuối, không dùng để chọn hay tinh chỉnh |

## Cấu trúc thư mục

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── data/          Dữ liệu đầu vào (không sửa)
├── script/        Mã nguồn pipeline
├── outputs/       Kết quả trung gian do script sinh ra
├── reports/       Báo cáo HTML
└── submission/    File nộp
```

### `data/` — dữ liệu đầu vào

| File | Nội dung | Số dòng |
|---|---|---|
| [sales.csv](data/sales.csv) | **Biến mục tiêu**: Date, Revenue, COGS theo ngày | 3.833 |
| [orders.csv](data/orders.csv) | Đơn hàng | 646.945 |
| [order_items.csv](data/order_items.csv) | Dòng sản phẩm trong đơn | 714.669 |
| [payments.csv](data/payments.csv) | Thanh toán | 646.945 |
| [shipments.csv](data/shipments.csv) | Giao hàng | 566.067 |
| [returns.csv](data/returns.csv) | Trả hàng | 39.939 |
| [reviews.csv](data/reviews.csv) | Đánh giá | 113.551 |
| [customers.csv](data/customers.csv) | Khách hàng | 121.930 |
| [products.csv](data/products.csv) | Sản phẩm và danh mục | 2.412 |
| [geography.csv](data/geography.csv) | Địa lý | 39.948 |
| [inventory.csv](data/inventory.csv) | Tồn kho theo kỳ chốt | 60.247 |
| [promotions.csv](data/promotions.csv) | Lịch chương trình khuyến mãi | 49 |
| [web_traffic.csv](data/web_traffic.csv) | Lượt truy cập web theo ngày | 3.652 |

Mô hình chỉ dùng trực tiếp `sales.csv`, `promotions.csv` và doanh thu theo danh mục (tổng hợp từ `orders`, `order_items`, `products`). Các bảng còn lại phục vụ EDA.

### `script/` — mã nguồn

| File | Vai trò |
|---|---|
| [01_eda.py](script/01_eda.py) | Bước 1: đọc và đối soát dữ liệu, phân tích xu hướng, mùa vụ, Tết, khuyến mãi, danh mục |
| [02_backtest.py](script/02_backtest.py) | Bước 2: huấn luyện 17 mô hình trên 5 fold, chấm điểm, chọn mô hình |
| [03_final_forecast.py](script/03_final_forecast.py) | Bước 3: huấn luyện lại trên toàn bộ dữ liệu, dự báo, tạo file nộp và dữ liệu giải thích mô hình |
| [04_report.py](script/04_report.py) | Bước 4: dựng báo cáo HTML 10 trang từ kết quả của ba bước trên |
| [common.py](script/common.py) | Dùng chung: đường dẫn, đọc dữ liệu, tạo đặc trưng, thước đo, bảng màu |
| [models.py](script/models.py) | Định nghĩa các mô hình và hàm `run_all` chạy tất cả trên một fold |
| [report.py](script/report.py) | Bộ dựng HTML: CSS, phân trang, bảng, thẻ số liệu, bố cục biểu đồ Plotly |

### `outputs/` — kết quả trung gian

| File | Sinh bởi | Nội dung |
|---|---|---|
| [eda_facts.json](outputs/eda_facts.json) | 01 | Các con số EDA |
| [eda_sections.json](outputs/eda_sections.json) | 01 | Nội dung HTML các mục EDA, dùng cho báo cáo |
| [category_daily.csv](outputs/category_daily.csv) | 01 | Revenue và COGS theo ngày × danh mục |
| [backtest_metrics.csv](outputs/backtest_metrics.csv) | 02 | Thước đo cho từng biến mục tiêu × mô hình × cách tính mức nền × fold |
| [lgb_tuning.csv](outputs/lgb_tuning.csv) | 02 | Kết quả lưới tham số LightGBM |
| [model_selection.json](outputs/model_selection.json) | 02 | Mô hình được chọn, xếp hạng, ensemble, chiến lược COGS |
| [preds/](outputs/preds/) | 02 | `{Revenue,COGS,Ratio}_{fold}.csv`: giá trị thực tế và dự báo của mọi mô hình; `_raw.pkl`: cache cho `--reuse` |
| [final_forecast.csv](outputs/final_forecast.csv) | 03 | Dự báo cuối, các mô hình thành viên, mức nền, dải 80% |
| [explain_importance.csv](outputs/explain_importance.csv) | 03 | Độ quan trọng của đặc trưng (gain, TreeSHAP, hoán vị) |
| [explain_dependence.csv](outputs/explain_dependence.csv) | 03 | Đóng góp TreeSHAP theo giá trị đặc trưng |
| [explain_shap_forecast.csv](outputs/explain_shap_forecast.csv) | 03 | Đóng góp TreeSHAP trên kỳ dự báo |
| [explain_components.csv](outputs/explain_components.csv) | 03 | Phân rã dự báo theo nhóm yếu tố mùa vụ |
| [explain_levels.csv](outputs/explain_levels.csv) | 03 | Mức nền theo năm của từng biến mục tiêu |
| [explain_coefs.csv](outputs/explain_coefs.csv) | 03 | Hệ số mô hình log-tuyến tính (khuyến mãi, đầu/cuối tháng) |

### `reports/` và `submission/`

| File | Nội dung |
|---|---|
| [reports/pipeline_report.html](reports/pipeline_report.html) | Báo cáo tương tác 10 trang, tự chứa (mở trực tiếp bằng trình duyệt, không cần mạng) |
| [submission/sample_submission.csv](submission/sample_submission.csv) | File mẫu của đề bài |
| [submission/submission.csv](submission/submission.csv) | **File nộp**: 548 dòng, cột Date, Revenue, COGS |

## Cách chạy

Yêu cầu Python 3.12.

```bash
pip install -r requirements.txt

cd script
python 01_eda.py              # vài chục giây
python 02_backtest.py         # lâu nhất: huấn luyện mọi mô hình trên 5 fold
python 03_final_forecast.py
python 04_report.py           # ghi reports/pipeline_report.html
```

- Phải chạy đúng thứ tự: mỗi bước đọc kết quả của bước trước trong `outputs/`.
- `python 02_backtest.py --reuse` chọn lại mô hình từ `outputs/preds/_raw.pkl` mà không huấn luyện lại.
- Chỉ sửa nội dung hay giao diện báo cáo thì chỉ cần chạy lại `04_report.py`.
- Trên Windows, nếu console báo lỗi mã hoá khi in tiếng Việt, đặt `PYTHONIOENCODING=utf-8` trước khi chạy.

## Báo cáo

[pipeline_report.html](reports/pipeline_report.html) gồm 10 trang, chuyển trang bằng thanh bên hoặc phím ← →:

1. Tóm tắt điều hành
2. Bài toán
3. Dữ liệu và EDA
4. Chiến lược mô hình
5. Chia dữ liệu
6. Feature Engineering
7. Mô hình và kết quả
8. Giải thích mô hình
9. Mô hình cuối và dự báo
10. Giới hạn và lưu ý

## Giới hạn cần biết

- Sai số ngày còn lớn (MAPE hold-out 19,1%); dự báo đáng tin hơn ở mức tổng tháng (lệch khoảng 7,4%). Trên hold-out mô hình dự báo thấp hơn thực tế 6,2%.
- Mức nền năm 2023–2024 là ngoại suy; một điểm gãy cấu trúc như năm 2019 sẽ không được dự báo trước.
- Lịch khuyến mãi tương lai là giả định chiếu từ các chương trình đã lặp lại trong quá khứ.
- Dải 80% là dải thực nghiệm từ sai số backtest, không phải khoảng tin cậy thống kê.

Chi tiết ở trang 10 của báo cáo.
