# Báo cáo Lab 21: tra giao dịch tương tự trong luồng phê duyệt thẻ

Họ tên: Bùi Ngọc Hùng · MSSV: 2A202603770 · Mã học viên (`--team`): `2A202603770`

Máy đo: CPU 12th Gen Intel(R) Core(TM) i5-12450H, số lõi 8 nhân vật lý / 12 luồng logic (`os.cpu_count() = 12`), RAM 16 GB (15,6 GiB khả dụng hệ thống), hệ điều hành Windows 11 Home Single Language (build 26200), compose dùng: `compose.yaml` (`d21lab-pg` ghim lõi 0–3, `d21lab-qdrant` ghim lõi 4–7, giới hạn 3 GB RAM mỗi container; các container không thuộc lab đã tắt trước khi đo).

Độ trung thực dữ liệu (`python lab.py prepare` & `python lab.py bank-prepare`):
- Cohere 100K: `train = (100000, 768)`, `test = (1000, 768)`, `published_gt_agreement@10 = 1.0`.
- PaySim (subset 100 000 dòng từ 2 770 409 giao dịch TRANSFER/CASH_OUT trong 6 362 620 giao dịch gốc): `fraud_rate = 0,00296` (8 213 ca gian lận), `transfer_share = 0,1924`, `legit_weight = 30,094`; tỉ lệ gian lận theo tuần tăng mạnh: tuần 0 = `0,00225`, tuần 1 = `0,00149`, tuần 2 = `0,00335`, tuần 3 = `0,01881`, tuần 4 = `0,02815`.
- Bộ sinh tầng B (`data/bank/tx-branch.parquet`, 200 000 dòng, 70 021 khách hàng, trung bình 2,86 dòng/khách, tỉ lệ chi nhánh lớn nhất/nhỏ nhất = `0,1906` / `0,00175`): `fraud_rate` = `0,00297` (PaySim: `0,00296`), `transfer_share` = `0,19` (PaySim: `0,1924`), `ks_log_amount_legit = 0,0053`, `ks_log_amount_fraud = 0,0324`, `drained_share_legit = 0,4277` (PaySim: `0,4265`), `drained_share_fraud = 0,9798` (PaySim: `0,9755`).

Quy ước: mọi con số phải có trong `results/`. Ghi đường dẫn tệp và dòng (hoặc tham số) sau mỗi số. 3–5 trang, memo Phần E tối đa 1 trang.

## Phần A: ngân sách SLO

**A1.** Bảng chia ngân sách 100 ms cho toàn bộ luồng phê duyệt thẻ đồng bộ (ước lượng kiến trúc cho luồng thực tế):

| Bước trong luồng phê duyệt | Ước lượng (ms) | Lý do |
|---|---:|---|
| Mạng, TLS, API Gateway & định tuyến | 15 | Vòng khứ hồi mạng từ card switch / POS qua gateway vào dịch vụ chống gian lận và trả quyết định |
| Lấy feature nóng & chuẩn hoá vector | 15 | Đọc số dư hiện tại, đếm velocity 24h từ feature store/Redis và biến đổi z-score |
| Rule engine (luật cứng) | 10 | Kiểm tra hạn mức, danh sách đen/trắng, velocity cực đoan trước hoặc song song với chấm điểm |
| **Tra vector** | **≤ 25 (p99)** | Tìm top-k giao dịch đã gắn nhãn tương tự nhất và tính điểm kNN theo trọng số khoảng cách |
| Mô hình ML chấm điểm tổng hợp | 15 | Suy luận mô hình (ví dụ GBDT/ensemble) kết hợp điểm kNN và feature giao dịch |
| Ghi quyết định & audit log đồng bộ tối thiểu | 10 | Ghi bản ghi quyết định (còn log chi tiết đẩy bất đồng bộ qua hàng đợi) |
| Dự phòng đuôi (tail jitter / GC / ghép nối) | 10 | Hấp thụ dao động mạng, lịch trình CPU và tích luỹ đuôi khi nhiều bước chạy nối tiếp |
| **Tổng ngân sách** | **100** | Đảm bảo phê duyệt thẻ trả lời đồng bộ; vượt ngưỡng sẽ rơi sang giám sát bất đồng bộ |

Vì sao SLO đặt trên p99 chứ không phải trung bình: Phân phối độ trễ dịch vụ mạng và cơ sở dữ liệu luôn lệch phải (đuôi dài do hàng đợi CPU, khoá, page fault, checkpoint/VACUUM). Giá trị trung bình (mean) hoặc trung vị (p50) che giấu phần đuôi: ở tải đỉnh 2 000 TPS, 1% đuôi tương đương ~20 giao dịch/giây (~72 000 giao dịch/giờ) bị chậm quá ngưỡng, có nguy cơ timeout hoặc rơi sang luồng hậu kiểm khiến gian lận lọt qua trước khi kịp chặn. Chính số đo trên máy này minh hoạ rõ điều đó: ở `results/fraud.csv` (dòng `index=none`), exact search có `p50_ms = 14,875 ms` (< 25 ms) nhưng `p99_ms = 32,69 ms` (vượt 25 ms); tương tự ở `results/ramp.csv` (`conc=32`), `mean_ms = 14,65 ms` và `p50_ms = 14,21 ms` vẫn dưới 25 ms nhưng `p99_ms = 27,14 ms` đã vi phạm SLO.

**A2.** Trên PaySim (`results/fraud.csv`, dòng `index=none`, `setting=exact`, bộ nhớ 70 119 dòng × 10 chiều, 1 client, sequential scan): `p50_ms = 14,875 ms` và `p99_ms = 32,69 ms` (với `recall = 1,0`, `catch_at_fpr = 0,8915`, `roc_auc = 0,9796`).
- **Có cần ANN ở quy mô này không?** Dù p50 vẫn dưới 25 ms, **p99 = 32,69 ms đã vượt ngân sách 25 ms ngay ở 1 client chưa có tải đồng thời** (nếu có nhiều client cùng quét tuần tự trên 4 lõi CPU, tranh chấp băng thông và hàng đợi còn đẩy p99 cao hơn nữa). Vì vậy ngay tại quy mô ~70 000 dòng trên Postgres này, exact search đã không còn đạt SLO p99 ≤ 25 ms.
- **Ước lượng quy mô bắt buộc dùng ANN:** Exact kNN có độ phức tạp tuyến tính $O(N \cdot d)$ khi bảng còn nằm trong RAM. Quy theo số đo máy này: chi phí `p99` khoảng `32,69 / 70,119 ≈ 0,466 ms` cho mỗi 1 000 dòng (và `p50` khoảng `0,212 ms` / 1 000 dòng). Do đó `p99` chạm trần 25 ms từ khoảng `70 119 × (25 / 32,69) ≈ 53 600` dòng (còn ngay cả `p50` cũng chạm 25 ms ở khoảng `117 800` dòng). Mở rộng tuyến tính lên 1 triệu dòng (10 chiều), exact search dự kiến mất ~212 ms (p50) / ~466 ms (p99); ở 100 triệu dòng là ~21 s (p50) / ~46 s (p99) và còn chậm gấp nhiều lần khi tràn RAM ra đĩa. Do đó từ quy mô hàng trăm nghìn dòng trở lên (hoặc vector nhiều chiều như 768 chiều ở Cohere), ANN là bắt buộc.

**A3.** Từ `results/ramp.csv` (`engine=pg-hnsw`, `build=""`, `params=ef_search=40`) và `results/ramp.png`:
- **Đầu gối (knee):** Thông lượng tăng nhanh theo `conc` từ `conc=1` (`219,8` QPS, `srvCPU = 0,52`), `conc=2` (`687,7` QPS, `srvCPU = 1,11`), `conc=4` (`1 529,5` QPS, `p99 = 4,03 ms`, `srvCPU = 2,27`), `conc=8` (`2 163,0` QPS, `p99 = 7,10 ms`, `srvCPU = 3,66`) và đạt đỉnh bão hoà tại **`conc=16`** (`2 365,4` QPS, `p99 = 12,52 ms`, `srvCPU = 3,90 / 4` lõi, `throttled_pct = 0,0%`). Lưu ý từ `conc=1` đến `conc=4`, độ trễ trung bình giảm nhẹ (4,55 → 2,61 ms) do cache nóng và CPU tăng xung khi có nhiều luồng; từ `conc=8` trở đi độ trễ tăng nhanh khi CPU chạm trần 4 lõi ghim. Từ `conc=16` sang `conc=32` và `conc=64`, QPS không tăng thêm mà đi ngang/giảm nhẹ (`2 185,7` và `2 242,0` QPS, `srvCPU = 3,84–3,90` lõi), trong khi `mean_ms` tăng gấp đôi mỗi bậc (`6,76 → 14,65 → 28,58 ms`) và **`p99` vượt 25 ms từ `conc=32`** (`27,14 ms`, lên `60,54 ms` ở `conc=64`). Như vậy vùng đầu gối nằm tại **`conc = 8–16`** (bắt đầu xếp hàng từ `conc=8`, bão hoà hoàn toàn tại `conc=16`).
- **Kiểm định luật Little (`L=X*R` so với `conc`):** Ở cả 7 mức tải trong `results/ramp.csv`, `littles_L` trùng khớp gần tuyệt đối với `conc`: `1,00` (1), `2,00` (2), `3,99` (4), `8,00` (8), `15,99` (16), `32,02` (32) và `64,08` (64) — sai lệch < 0,2%. Điều này xác nhận closed-loop giữ đúng số request đồng thời và giải thích trực tiếp hiện tượng sau đầu gối: khi thông lượng $X$ đã chạm trần 4 lõi (~2 200–2 365 QPS), mọi mức tăng thêm của `conc` chỉ chuyển thẳng thành thời gian chờ $R \approx \text{conc}/X_{\max}$.
- **Số replica cho 2 000 TPS giờ cao điểm (giữ p99 ≤ 25 ms):**
  - Nếu lấy đỉnh read-only ở `conc=16` (`2 365,4` QPS, `p99 = 12,52 ms`), về mặt số học $\lceil 2\,000 / 2\,365,4 \rceil = 1$ replica, nhưng chạy ở `3,90/4` lõi (97,5% CPU) không có biên an toàn: chỉ cần burst nhẹ lên `conc=32` là `p99` vỡ lên `27,14 ms`; ngoài ra số đo `ramp` là read-only (chưa có tải ghi/xoá Phần D) và là closed-loop (đánh giá thấp đuôi p99 so với open-loop thật).
  - Nếu chọn điểm vận hành an toàn trước đầu gối, tại `conc=4` (`1 529,5` QPS, `p99 = 4,03 ms`, `srvCPU = 2,27/4` lõi ≈ 57% tải CPU), cần $\lceil 2\,000 / 1\,529,5 \rceil = 2$ replica để gánh tải thường trực, cộng tối thiểu **1 replica dự phòng N+1** cho chịu lỗi/bảo trì (rolling restart, VACUUM) $\Rightarrow$ **khuyến nghị 3 replica** (tối thiểu 2 replica active; còn nếu chọn vận hành sát hơn ở `conc=8` với `2 163,0` QPS và 91,5% CPU thì vẫn cần tối thiểu 2 replica để vừa giữ dư địa burst vừa có N+1).

## Phần B: index và đánh đổi

**B1.** Bảng cấu hình (ít nhất 3, tính cả `pg-hnsw`, có ít nhất 1 Postgres không phải HNSW float32 và 1 Qdrant có nén). Kèm `results/pareto.png`.

| engine | `--opt` | build (s) | dung lượng (MB) | RAM (MB) | `--set` rẻ nhất đạt recall ≥ 0,90 | recall | QPS |
|---|---|---:|---:|---:|---|---:|---:|
| _(điền)_ | _(điền)_ | _(điền)_ | _(điền)_ | _(điền)_ | _(điền)_ | _(điền)_ | _(điền)_ |

VectorChord so với HNSW (thời gian build và cái giá phải trả): _(điền)_. `halfvec` giảm dung lượng bao nhiêu, và vì sao QPS có thể tăng: _(điền)_

**B2.** Ba lần chạy lại cùng một điểm (cấu hình: _(điền)_): QPS _(điền)_, recall _(điền)_. Khác biệt tối thiểu đáng tin giữa hai cấu hình: _(điền)_

**B3.** Bảng PaySim (`results/fraud.csv`):

| index | tham số | recall@k | fill | catch@1% | AUC | p99 (ms) |
|---|---|---:|---:|---:|---:|---:|
| _(điền)_ | _(điền)_ | _(điền)_ | _(điền)_ | _(điền)_ | _(điền)_ | _(điền)_ |

- **B3a.** Cấu hình có `fill` < 1, vì sao, có exception không, metric production nào phát hiện: _(điền)_
- **B3b.** Mức giảm recall so với mức giảm catch@1% ở (i) `ef_search` nhỏ nhất và (ii) m=4, và cơ chế: _(điền)_
- **B3c.** Exact so với ANN, và lập luận ở quy mô 100 triệu giao dịch: _(điền)_
- **B3d.** Độ trôi theo tuần và liên hệ với luật độ tươi: _(điền)_

## Phần C: lọc theo chi nhánh và RLS

Bảng Phần C (`results/branch.csv`):

| chi nhánh (tỉ lệ) | chế độ | fill | recall | p99 (ms) | `foreign_rows` | `plan` |
|---|---|---:|---:|---:|---:|---|
| _(điền)_ | _(điền)_ | _(điền)_ | _(điền)_ | _(điền)_ | _(điền)_ | _(điền)_ |

- **C1.** Fill kỳ vọng tính tay (`ef_search` × tỉ lệ chi nhánh) so với số đo, và vì sao kiểm thử "0 dòng lạ" chưa đủ: _(điền)_
- **C2.** Đường planner chọn ở chi nhánh nhỏ nhất, chi phí exact-btree ở chi nhánh 10%, luật chọn đường theo kích thước chi nhánh: _(điền)_
- **C3.** `iterative-strict` so với `iterative-relaxed`, và vì sao phải sắp xếp lại bên ngoài: _(điền)_
- **C4.** Kết quả `leak` (`results/leak-*.json`):

| phép thử | số dòng thấy | dòng chi nhánh khác | ý nghĩa |
|---|---:|---:|---|
| _(điền)_ | _(điền)_ | _(điền)_ | _(điền)_ |

  Cách sửa và kiểm thử CI cho từng đường lách trong bốn đường ở docs/GUIDE.md mục 2.4: _(điền)_
- **C5.** Cơ chế bắt buộc filter `branch_id` cho Qdrant và cái giá của nó: _(điền)_

## Phần D: cuộc đua giờ cao điểm

Dòng leaderboard tốt nhất (`results/leaderboard.csv`) và `results/race-*.json` tương ứng: _(điền)_

`insert_lag_p99_s`: _(điền)_ · `erasure_lag_p99_s`: _(điền)_ · `write_ratio`: _(điền)_

Năm câu giải thích, mỗi câu dẫn số đo Phần A–C:
1. _(điền)_
2. _(điền)_
3. _(điền)_
4. _(điền)_
5. _(điền)_

## Phần E: memo kiến trúc cho hội đồng rủi ro (tối đa 1 trang)

Lựa chọn (pgvector trong Postgres sẵn có / Qdrant tách riêng / kết hợp): _(điền)_

1. **Số đo** (p99, QPS tại recall ≥ 0,90, catch@1% ở cấu hình chọn, fill ở chi nhánh 1%): _(điền)_
2. **Cô lập chi nhánh** (cơ chế, đường rò đã kiểm thử, rủi ro còn lại): _(điền)_
3. **Dữ liệu nhạy cảm và quyền xoá** (dẫn đúng điều, khoản; cơ chế xoá theo `customer_id`; `erasure_lag_p99_s` so với thời hạn; VACUUM và optimizer; khi nào được giữ lại hồ sơ và vector nằm ở đâu): _(điền)_
4. **Vận hành theo TT 09/2020** (cấp độ hệ thống, loại thông tin và mã hoá khi lưu, sao lưu và khôi phục, log, tài khoản dịch vụ; thêm một hệ thống thì phải làm thêm gì): _(điền)_
5. **Rollback** (cách quay lại và thời gian): _(điền)_
6. **Giới hạn của bằng chứng**: _(điền)_

## Ghi chú dùng AI

Công cụ đã dùng, dùng vào việc gì, phần nào bạn tự kiểm lại bằng số đo: _(điền)_
