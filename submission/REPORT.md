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

**B1.** Bảng cấu hình đo trên Cohere 100K (95 000 vector × 768 chiều, `results/sweep.csv`, `conc=8`, kèm biểu đồ biên Pareto `results/pareto.png` và `results/state.json`):

| engine | `--opt` | build (s) | dung lượng (MB) | RAM (MB) | `--set` rẻ nhất đạt recall ≥ 0,90 | recall | QPS |
|---|---|---:|---:|---:|---|---:|---:|
| `pg-hnsw` | `""` (m=16, efc=64) | 72,3 | 371,1 | 885,3 | `ef_search=20` | 0,9021 | 2 891,4 |
| `pg-vchordrq` | `""` (lists=300, threads=4) | 15,2 | 394,4 | 878,3 | `probes=10` | 0,9036 | 1 980,6 |
| `pg-halfvec` | `""` (m=16, efc=64) | 69,1 | 185,6 | 890,6 | `ef_search=20` | 0,9044 | 2 825,6 |
| `qd-int8`* | `""` (m=16, efc=64, int8) | 10,1 | 755,0 | 840,0 | `ef=32` | 0,9047 | 1 894,0 |
| `qd-turbo`* | `""` (m=16, efc=64, bits4) | 12,1 | 367,0 | 454,6 | `ef=32` | 0,9022 | 1 813,8 |
| `qd-binary`* | `""` (m=16, efc=64, 1-bit) | 6,3 | 635,0 | 708,9 | _(không đạt; tối đa 0,6530 ở ef=256)_ | 0,6530 | 1 888,4 |

_\*Lưu ý quan trọng về số đo Qdrant (`results/sweep.csv`, dòng 24–38): trên Windows, `ProcessPoolExecutor(spawn)` khởi chạy 4 tiến trình nạp `qdrant_client` mất ~3,5–4 s > cửa sổ `warm=3,0 s` của `vlab/bench.py`, nên mọi dòng Qdrant ghi `errors=8` (`client ready after the measurement window started`) và `server_cores` chỉ `1,27–2,31` / 4 lõi (so với `3,40–3,78` lõi ở Postgres). Vì vậy QPS của Qdrant trong bảng trên bị kéo thấp do hụt ~1 s đầu cửa sổ đo 8 s trên phía client Windows, không phản ánh trần thông lượng thực của server Qdrant; ngoài ra `qd-int8` và `qd-turbo` vẫn giữ `p99(c=8) = 7,69–8,92 ms` và `qd-turbo` chỉ dùng `454,6 MB` RAM (~51% so với `pg-hnsw`). Với `qd-binary`, nén 1-bit kết hợp `oversampling=2,0` mặc định chỉ chấm lại 20 ứng viên nên recall chạm trần `0,6530`._

VectorChord so với HNSW (thời gian build và cái giá phải trả): `pg-vchordrq` build trong `15,2 s` so với `72,3 s` của `pg-hnsw` (**nhanh gấp 4,76 lần**), nhờ phân cụm k-means (300 cụm) và lượng tử hoá RaBitQ song song 4 luồng rẻ hơn nhiều so với chèn tuần tự vào đồ thị đa tầng HNSW. Đổi lại: dung lượng index cao hơn nhẹ (`394,4` vs `371,1 MB`), thông lượng QPS tại cùng mức recall thấp hơn rõ rệt (`1 980,6` vs `2 891,4` QPS tại recall ~0,903 — thấp hơn 31,5%; `1 422,8` vs `2 087,0–2 196,1` QPS tại recall ~0,954), độ trễ p99 cao hơn (`8,54` vs `5,33 ms`), và họ IVF có rủi ro trôi tâm cụm khi phân phối dữ liệu thay đổi theo thời gian.

`halfvec` giảm dung lượng bao nhiêu, và vì sao QPS có thể tăng: `pg-halfvec` giảm dung lượng index từ `371,1 MB` (`pg-hnsw` float32) xuống `185,6 MB` (**giảm đúng 50,0%**), do lưu mỗi chiều 2 byte (float16) thay vì 4 byte (float32). Ở các mức `ef_search` trung bình đến cao (`results/sweep.csv`, dòng 20–23 so với dòng 4–7), `pg-halfvec` cho QPS cao hơn `pg-hnsw` (`2 256,6` vs `2 087,0–2 196,1` tại `ef_search=40`; `1 514,9` vs `1 429,5` tại `ef_search=80`; `967,1` vs `880,9` tại `ef_search=160`; `576,0` vs `523,9` tại `ef_search=320`) vì một nửa kích thước vector đồng nghĩa giảm một nửa băng thông bộ nhớ, tăng mật độ nút trên mỗi trang 8 KB của Postgres, giảm tỉ lệ cache miss ở L2/L3 CPU và `shared_buffers` trong khi bước tính khoảng cách HNSW chủ yếu bị nghẽn băng thông bộ nhớ (memory-bandwidth bound).

**B2.** Ba lần chạy lại cùng một điểm (cấu hình: `pg-hnsw`, `build=""`, `ef_search=40`, `conc=8`, `results/sweep.csv` dòng 8–10): `QPS = 2 129,5; 2 187,9; 2 196,1` (trung bình `2 171,2`, độ lệch chuẩn mẫu `36,3` QPS, biên độ `max − min = 66,6` QPS ≈ **3,1%**; nếu tính cả lần sweep đầu dòng 4 là `2 087,0` thì biên độ 4 lần là `109,1` QPS ≈ **5,1%**), `recall = 0,9534` ở cả 3 lần (dao động `0,0000` do index và tập truy vấn cố định). Khác biệt tối thiểu đáng tin giữa hai cấu hình: cần lớn hơn mức dao động đo được ít nhất 2–3 lần, tức **≥ 7–10% QPS** (khoảng 150–200 QPS ở vùng ~2 000 QPS). Do đó chênh lệch `2,3%` giữa `pg-hnsw` (`2 891,4`) và `pg-halfvec` (`2 825,6`) tại `ef_search=20` nằm trong nhiễu đo, còn chênh lệch `31,5%` giữa `pg-hnsw` và `pg-vchordrq` là hoàn toàn đáng tin.

**B3.** Bảng PaySim (`results/fraud.csv`, bộ nhớ 70 119 dòng × 10 chiều, 9 526 truy vấn trong đó 4 526 ca gian lận, `k=10`; mỗi cấu hình HNSW chạy 3 lần build độc lập để đo dao động đồ thị ngẫu nhiên):

| index | tham số (build / setting) | recall@10 | fill | catch@1% | AUC | p99 (ms) |
|---|---|---:|---:|---:|---:|---:|
| `none` | exact (dòng 2) | 1,0000 | 1,0000 | 0,8915 | 0,9796 | 32,690 |
| `hnsw` | m=16, efc=64 · `ef_search=5` (3 lần, dòng 3/8/13) | 0,4836 / 0,4897 / 0,4744 | 0,5004–0,5006 | 0,8891 / 0,8809 / 0,8546 | 0,9549–0,9678 | 4,780–9,477 |
| `hnsw` | m=16, efc=64 · `ef_search=10` (3 lần, dòng 4/9/14) | 0,9591 / 0,9707 / 0,9365 | 1,0000 | 0,8829 / 0,8853 / 0,8612 | 0,9729–0,9792 | 4,839–10,059 |
| `hnsw` | m=16, efc=64 · `ef_search=20` (3 lần, dòng 5/10/15) | 0,9637 / 0,9731 / 0,9413 | 1,0000 | 0,8853 / 0,8869 / 0,8665 | 0,9736–0,9793 | 4,563–10,065 |
| `hnsw` | m=16, efc=64 · `ef_search=40` (3 lần, dòng 6/11/16) | 0,9685 / 0,9754 / 0,9478 | 1,0000 | 0,8880 / 0,8867 / 0,8646 | 0,9746–0,9795 | 4,189–8,513 |
| `hnsw` | m=16, efc=64 · `ef_search=100` (3 lần, dòng 7/12/17) | 0,9729 / 0,9776 / 0,9593 | 1,0000 | 0,8884 / 0,8924 / 0,8745 | 0,9777–0,9795 | 5,871–7,602 |
| `hnsw` | m=4, efc=16 · `ef_search=5` (3 lần, dòng 18/22/26) | 0,4457 / 0,4594 / 0,3548 | 0,5001–0,5006 | 0,8659 / 0,8760 / 0,8230 | 0,9532–0,9609 | 5,007–6,788 |
| `hnsw` | m=4, efc=16 · `ef_search=10` (3 lần, dòng 19/23/27) | 0,8396 / 0,8484 / 0,6453 | 1,0000 | 0,8791 / 0,8745 / 0,8491 | 0,9719–0,9746 | 5,185–7,055 |
| `hnsw` | m=4, efc=16 · `ef_search=20` (3 lần, dòng 20/24/28) | 0,8527 / 0,8611 / 0,6616 | 1,0000 | 0,8820 / 0,8820 / 0,8506 | 0,9735–0,9771 | 4,155–8,562 |
| `hnsw` | m=4, efc=16 · `ef_search=40` (3 lần, dòng 21/25/29) | 0,8609 / 0,8712 / 0,6826 | 1,0000 | 0,8873 / 0,8911 / 0,8495 | 0,9741–0,9785 | 4,588–10,028 |
| `ivfflat` | lists=265 · `probes=1` (dòng 30) | 0,8776 | 0,9979 | 0,8902 | 0,9787 | 4,963 |
| `ivfflat` | lists=265 · `probes=2` (dòng 31) | 0,9778 | 1,0000 | 0,8913 | 0,9791 | 5,177 |
| `ivfflat` | lists=265 · `probes=4` (dòng 32) | 0,9982 | 1,0000 | 0,8915 | 0,9796 | 5,739 |
| `ivfflat` | lists=265 · `probes=8` (dòng 33) | 0,9999 | 1,0000 | 0,8915 | 0,9796 | 7,598 |
| `ivfflat` | lists=265 · `probes=32` (dòng 34) | 1,0000 | 1,0000 | 0,8915 | 0,9796 | 13,785 |

- **B3a.** Hai nhóm cấu hình có `fill < 1` trong `results/fraud.csv`: (1) mọi dòng `hnsw.ef_search=5` (dòng 3, 8, 13, 18, 22, 26) đều chỉ có `fill = 0,5001–0,5006` vì danh sách ứng viên động của HNSW bị chặn ở 5 nút (`ef_search = 5 < k = 10`) nên pgvector chỉ trả về tối đa 5 dòng thay vì 10; (2) `ivfflat` với `lists=265, probes=1` (dòng 30) có `fill = 0,9979` vì một số cụm Voronoi nhỏ có ít hơn 10 bản ghi khi chỉ quét đúng 1 cụm. Lỗi này **không hề phát sinh exception**: SQL xem việc trả về ít hơn `LIMIT 10` dòng là hoàn toàn hợp lệ. Trong production cần theo dõi metric **`result_fill_ratio = returned_rows / k`** (tỉ lệ truy vấn trả thiếu `returned_rows < k`, hoặc `p01`/`min` của `fill_ratio`) và đặt cảnh báo ngay khi tỉ lệ truy vấn thiếu hàng xóm vượt ngưỡng (ví dụ > 0,1%).
- **B3b.** So với mốc exact (`recall = 1,0000`, `catch@1% = 0,8915`), hai cách làm recall giảm tác động rất khác nhau tới `catch@1%`:
  - *(i) HNSW `m=16, efc=64` tại `ef_search=5`*: `recall` tụt mạnh ~51–53 điểm phần trăm xuống `0,4744–0,4897` (TB `0,4826`), chủ yếu do cắt cơ học `fill ≈ 0,50` (chỉ trả về 5 hàng xóm gần nhất), nhưng `catch@1%` chỉ giảm trung bình `1,66` điểm phần trăm (`0,8891 / 0,8809 / 0,8546`, TB `0,8749`; ở lần 1 thậm chí chỉ giảm `0,0024`). Cơ chế: điểm gian lận dùng trọng số nghịch đảo khoảng cách $w = 1/(d + 0,001)$ (`vlab/bank.py:227`), và các ca gian lận PaySim co cụm chặt theo mẫu rút cạn tài khoản (`drained_share_fraud = 0,9755`). Top 1–5 hàng xóm rất gần ($d \approx 0$) quyết định gần như toàn bộ điểm, nên mất các hàng xóm hạng 6–10 làm recall giảm một nửa nhưng `catch@1%` giảm ít.
  - *(ii) HNSW `m=4, efc=16` (`ef_search=10..40`, `fill=1,00`)*: tuy `fill` đủ 10 dòng, đồ thị rất thưa (bậc tối đa `m=4`) dễ rơi vào cực tiểu cục bộ và bỏ sót chính các hàng xóm **gần nhất** (hạng 1–3). Đặc biệt, vì HNSW chọn tầng nút ngẫu nhiên, **dao động giữa các lần build rất lớn**: ở `ef_search=40`, lần 2 đạt `recall = 0,8712, catch@1% = 0,8911` (gần bằng exact), nhưng lần 3 tụt mạnh xuống `recall = 0,6826, catch@1% = 0,8495` (mất 4,2 điểm phần trăm catch; độ trải giữa 3 lần build là `0,0416`, lớn hơn cả độ chênh trung bình giữa `m=16` [`0,8798`] và `m=4` [`0,8760`]!). Ngay cả `m=16` cũng có độ trải `0,0234` giữa các lần build (`0,8646–0,8880` ở `ef_search=40`), cho thấy trên dữ liệu bảng có nhiều điểm trùng/cụm dày, HNSW dễ nhạy với hạt giống đồ thị hơn `IVFFlat` (`probes=4` đạt `recall = 0,9982`, `catch@1% = 0,8915` ngang exact ở `p99 = 5,74 ms`).
  - *Kết luận cho hội đồng:* Phải đặt kiểm soát trên **cả hai** (`recall@k` + `fill` lẫn `catch@FPR`). `recall@k` và `fill` đo được tức thì sau mỗi lần build/thay đổi index mà không cần chờ nhãn gian lận thực tế (vốn trễ nhiều ngày/tuần khi khách tra soát), giúp chặn sớm một đồ thị xây xấu như lần 3 của `m=4`; còn `catch@FPR` đánh giá offline/shadow trước triển khai là thước đo quyết định tác động tiền thật vì hai lỗi làm giảm recall bằng nhau có thể gây thiệt hại nghiệp vụ rất khác nhau.
- **B3c.** Ngay trên 70 119 dòng PaySim, exact search đã có `p99 = 32,69 ms` (> 25 ms), trong khi ANN (`IVFFlat probes=4` đạt `p99 = 5,74 ms`, giảm **5,7×**, giữ nguyên `catch@1% = 0,8915`; hoặc `HNSW m=16 ef_search=40` đạt `p99 = 4,19–8,51 ms`, giảm **3,8–7,8×**). Do đó ANN mua trực tiếp khả năng **lọt ngân sách 25 ms p99** và dự địa CPU cho tải đồng thời. Ở quy mô **100 triệu giao dịch** (gấp ~1 426× bộ nhớ PaySim): exact kNN $O(N \cdot d)$ cần quét tối thiểu ~4 GB dữ liệu vector (10 chiều float32) hoặc ~307 GB (768 chiều float32) cho **mỗi một truy vấn**, đẩy p99 từ hàng chục giây (khi còn trong RAM) tới hàng phút khi tràn đĩa — hoàn toàn bất khả thi trong luồng 25 ms. Khi đó ANN ($O(\log N)$ với HNSW hoặc $O(\sqrt{N})$ với IVF + lượng tử hoá/DiskANN) là điều kiện bắt buộc để tồn tại, không còn là tối ưu tuỳ chọn.
- **B3d.** Trong `bank-prepare`, tỉ lệ gian lận của PaySim trôi mạnh theo tuần: tuần 0 = `0,00225`, tuần 1 = `0,00149`, tuần 2 = `0,00335`, tuần 3 = `0,01881`, tuần 4 = `0,02815` (tăng > 12× so với tuần 0 và > 18× so với tuần 1). Nếu bộ nhớ vector "già" đi (không cập nhật các thủ đoạn/cụm gian lận mới xác nhận), giao dịch gian lận mới rơi vào vùng chỉ có hàng xóm hợp lệ cũ hoặc không có mẫu tương tự gần $\Rightarrow$ `catch@1%` suy giảm âm thầm dù `recall@k` trên tập tĩnh vẫn đạt 0,99. Đó chính là lý do Phần D áp đặt ràng buộc độ tươi **`insert_lag_p99_s ≤ 2 s`** (ca gian lận vừa xác nhận phải tra được ngay trong bộ nhớ) và tại sao các index dạng IVF còn cần kế hoạch huấn luyện lại tâm cụm (retrain centroids) định kỳ khi phân phối dữ liệu dịch chuyển.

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
