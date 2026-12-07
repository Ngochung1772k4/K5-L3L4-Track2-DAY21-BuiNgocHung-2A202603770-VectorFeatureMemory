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

Bảng Phần C (`results/branch.csv`, 180 000 giao dịch, 300 truy vấn, `k=10`, `ef_search=40`, chạy 2 lần để đo dao động p99; `p99` hiển thị dạng `lần 1 / lần 2`):

| chi nhánh (tỉ lệ) | chế độ | fill | recall | p99 (ms) | `foreign_rows` | `plan` |
|---|---|---:|---:|---:|---:|---|
| Branch 1 (9,78%, 17 605 dòng) | `post-filter` | 0,391 | 0,3700 | 2,83 / 4,73 | 0 | `HNSW index scan` |
| Branch 1 (9,78%) | `iterative-strict` | 1,000 | 0,9013 | 4,31 / 5,51 | 0 | `HNSW index scan` |
| Branch 1 (9,78%) | `iterative-relaxed` | 1,000 | 0,9070 | 13,01 / 4,05 | 0 | `HNSW index scan` |
| Branch 1 (9,78%) | `exact-btree` | 1,000 | 1,0000 | 18,28 / 19,48 | 0 | `btree bitmap + sort` |
| Branch 1 (9,78%) | `rls` | 0,391 | 0,3700 | 21,17 / 19,56 | 0 | `HNSW index scan` |
| Branch 1 (9,78%) | `rls-iterative` | 1,000 | 0,9013 | 14,77 / 17,58 | 0 | `HNSW index scan` |
| Branch 1 (9,78%) | `qdrant` | 1,000 | 0,9967 | 15,68 / 9,14 | 0 | `qdrant filtered HNSW: 17605 points match, full_scan_threshold ~2560 vectors` |
| Branch 18 (1,04%, 1 864 dòng) | `post-filter` | 0,043 | 0,0430 | 4,79 / 7,13 | 0 | `HNSW index scan` |
| Branch 18 (1,04%) | `iterative-strict` | 1,000 | 0,8863 | 28,25 / 26,05 | 0 | `HNSW index scan` |
| Branch 18 (1,04%) | `iterative-relaxed` | 1,000 | 0,9263 | 19,54 / 14,89 | 0 | `HNSW index scan` |
| Branch 18 (1,04%) | `exact-btree` | 1,000 | 1,0000 | 7,12 / 10,03 | 0 | `btree bitmap + sort` |
| Branch 18 (1,04%) | `rls` | 0,043 | 0,0430 | 17,42 / 23,07 | 0 | `HNSW index scan` |
| Branch 18 (1,04%) | `rls-iterative` | 1,000 | 0,8863 | 38,07 / 40,89 | 0 | `HNSW index scan` |
| Branch 18 (1,04%) | `qdrant` | 1,000 | 1,0000 | 13,06 / 10,00 | 0 | `qdrant payload-index scan (exact): 1864 points match, full_scan_threshold ~2560 vectors` |
| Branch 95 (0,20%, 358 dòng) | `post-filter` | 1,000 | 1,0000 | 6,11 / 6,04 | 0 | `btree bitmap + sort` |
| Branch 95 (0,20%) | `iterative-strict` | 1,000 | 1,0000 | 5,55 / 3,82 | 0 | `btree bitmap + sort` |
| Branch 95 (0,20%) | `iterative-relaxed` | 1,000 | 1,0000 | 7,28 / 2,53 | 0 | `btree bitmap + sort` |
| Branch 95 (0,20%) | `exact-btree` | 1,000 | 1,0000 | 5,13 / 3,20 | 0 | `btree bitmap + sort` |
| Branch 95 (0,20%) | `rls` | 1,000 | 1,0000 | 18,59 / 27,13 | 0 | `btree bitmap + sort` |
| Branch 95 (0,20%) | `rls-iterative` | 1,000 | 1,0000 | 26,21 / 10,56 | 0 | `btree bitmap + sort` |
| Branch 95 (0,20%) | `qdrant` | 1,000 | 1,0000 | 13,04 / 6,47 | 0 | `qdrant payload-index scan (exact): 358 points match, full_scan_threshold ~2560 vectors` |

- **C1.** Khi pgvector lọc sau index HNSW (`post-filter` và `rls`, tắt `iterative_scan`), đồ thị chỉ trả tối đa `ef_search = 40` ứng viên toàn bảng rồi mới lọc theo `branch_id`, nên số dòng kỳ vọng qua bộ lọc là $40 \times \text{share}$ và `fill` kỳ vọng $= (40 \times \text{share}) / 10 = 4 \times \text{share}$:
  - **Branch 1 (`share = 0,0978`):** kỳ vọng `40 × 0,0978 / 10 = 0,391` — đo thực tế ở cả `post-filter` và `rls` (`results/branch.csv` dòng 2, 6, 23, 27) đúng bằng **`0,391`** (`recall = 0,3700`).
  - **Branch 18 (`share = 0,0104`):** kỳ vọng `40 × 0,0104 / 10 = 0,0416` — đo thực tế ở cả `post-filter` và `rls` (dòng 9, 13, 30, 34) là **`0,043`** (`recall = 0,0430`).
  - **Branch 95 (`share = 0,0020`):** nếu dùng HNSW post-filter sẽ chỉ còn `0,008`, nhưng thực tế đo được **`fill = 1,000, recall = 1,0000`** (dòng 16, 20, 37, 41) vì với chỉ 358 dòng, planner của Postgres đã tự bỏ qua HNSW để chuyển sang `btree bitmap + sort`.
  - *Giao dịch viên ở chi nhánh 1% (branch 18) sẽ thấy gì?* Với `fill = 0,043` (trung bình chỉ 0,43 kết quả trên 10 dòng yêu cầu), đa số truy vấn sẽ hiển thị **danh sách trống (0 giao dịch tương tự)** hoặc chỉ 1–2 dòng, làm điểm gian lận kNN tê liệt dù chi nhánh có 1 864 giao dịch lịch sử.
  - *Vì sao kiểm thử chỉ đếm "0 dòng lạ" chưa đủ?* Cả `post-filter` và `rls` ở branch 1 và branch 18 đều có `foreign_rows = 0` (vượt qua kiểm thử an ninh!) trong khi chất lượng tra cứu đã hỏng nặng (`recall = 0,043` ở branch 18; thậm chí quên đặt `app.branch_id` cũng trả 0 dòng và `foreign_rows = 0`). Bộ kiểm thử bắt buộc phải kiểm song song **an ninh (`foreign_rows == 0`)** và **độ đầy/chất lượng (`fill == 1,0`, `recall ≥ ngưỡng`)**.
- **C2.** Ở chi nhánh nhỏ nhất (branch 95, `0,20%`, 358 dòng), planner của Postgres ở mọi chế độ đều chọn **`btree bitmap + sort`** (`results/branch.csv` dòng 16–21, 37–42): quét hết toàn bộ 358 dòng của chi nhánh qua btree `branch_id` rồi tính khoảng cách L2 chính xác và sắp xếp → cho **`recall = 1,0000`**, `fill = 1,0` và p99 chỉ `2,53–7,28 ms` (không RLS). Ngược lại, ở chi nhánh 10% (branch 1, 17 605 dòng), `exact-btree` tốn tới **`p50 = 10,51–11,70 ms`, `p99 = 18,28–19,48 ms`** (dòng 5, 26) ngay ở 1 client — sát trần 25 ms và chậm gấp ~3,5–4× so với `iterative-strict` (`p99 = 4,31–5,51 ms`). Trong khi đó ở chi nhánh 1% (branch 18, 1 864 dòng), `exact-btree` lại vượt trội cả về recall (`1,0000`) lẫn độ trễ (`p99 = 7,12–10,03 ms`) so với `iterative-strict` (`recall = 0,8863`, `p99 = 26,05–28,25 ms`) và `rls-iterative` (`p99 = 38,07–40,89 ms`).
  - *Luật chọn đường theo kích thước chi nhánh:* Với vector 10 chiều như bảng giao dịch này, đặt ngưỡng phân nhánh quanh **~2 000–3 000 dòng/chi nhánh** (~1–1,5% bảng): dưới ngưỡng thì đi đường **`btree + exact sort`** (bảo đảm `recall = 1,0`, `p99 ≤ 10 ms`); trên ngưỡng thì đi đường **HNSW + `iterative_scan`** (hoặc filtered HNSW) để tránh quét tuần tự hàng chục nghìn dòng. (Nếu số chiều vector tăng lên 768 chiều, chi phí exact tăng tỷ lệ với số chiều nên ngưỡng chuyển đổi phải giảm tương ứng.)
- **C3.** So sánh `iterative-strict` với `iterative-relaxed` (`results/branch.csv`, rõ nhất ở chi nhánh chọn lọc cao branch 18 = 1,04%, dòng 10–11 & 31–32): `iterative-strict` đạt `recall = 0,8863`, `p99 = 28,25 / 26,05 ms` (vượt ngân sách 25 ms ở cả hai lần đo), còn `iterative-relaxed` tăng `recall` lên **`0,9263` (+4,0 điểm phần trăm)** và hạ `p99` xuống **`19,54 / 14,89 ms`** (giảm 31–43%, lọt dưới 25 ms ở cả hai lần). (Ở branch 1 = 9,78%, chênh lệch p99 giữa hai lần đo `13,01 / 4,05 ms` so với `4,31 / 5,51 ms` nằm trong dao động 300 truy vấn 1 client; `recall` tăng nhẹ từ `0,9013` lên `0,9070`.)
  - *Đánh đổi:* `strict_order` ép HNSW duyệt giữ thứ tự khoảng cách chặt nên tốn nhiều bước hơn và dễ chạm trần `hnsw.max_scan_tuples` ở chi nhánh nhỏ; `relaxed_order` nới lỏng thứ tự trong lúc duyệt để tìm nhanh hơn và mở rộng sâu hơn, đổi lại tập hàng xóm trả về từ index có thể hơi lệch thứ tự khoảng cách.
  - *Vì sao phải sắp xếp lại bên ngoài (`vlab/txstore.py:148-151`):* Câu SQL dùng `WITH c AS MATERIALIZED (... ORDER BY emb <-> q LIMIT k) SELECT ... FROM c ORDER BY d + 0`. `MATERIALIZED` chặn planner gộp truy vấn, còn `+ 0` buộc PostgreSQL 17+ phải thực sự sort lại (tránh planner tưởng dữ liệu đã có thứ tự và bỏ bước sort). Nếu quên sắp xếp lại bên ngoài, danh sách trả về bị sai thứ tự khoảng cách (hàng xóm gần nhất không nằm ở hạng 1), làm sai kết quả hiển thị hoặc sai nếu tầng ứng dụng lấy tiếp top-m nhỏ hơn.
- **C4.** Kết quả 8 phép thử `leak` (`results/leak-20261207-174653.json`, cả 8/8 đều đạt `pass: true` — "đúng kỳ vọng"):

| phép thử | số dòng thấy | dòng chi nhánh khác | ý nghĩa |
|---|---:|---:|---|
| `analyst + SET LOCAL branch` | 1 864 | 0 | Đường an toàn: role thường + `SET LOCAL` chỉ thấy đúng chi nhánh 18 |
| `analyst, quên đặt branch` | 0 | 0 | Fail-closed: thiếu `app.branch_id` thì policy trả 0 dòng, không lộ dữ liệu |
| `pool: request trước SET (session), request sau quên` | 17 605 | 17 605 | **Rò chéo chi nhánh**: `SET` mức session bám lại trên kết nối pool, request sau đọc trọn chi nhánh 1 |
| `view của superuser (security_invoker=false)` | 180 000 | 178 136 | **Rò toàn ngân hàng**: view mặc định chạy quyền owner (superuser), bỏ qua RLS |
| `view security_invoker=true` | 1 864 | 0 | Cách sửa đúng: view chạy bằng quyền người gọi (`analyst`), RLS có hiệu lực |
| `hàm SECURITY DEFINER (top-k)` | 10 | 8 | **Rò chéo top-k**: hàm chạy quyền owner nên 8/10 hàng xóm đến từ chi nhánh khác |
| `hàm SECURITY INVOKER (top-k)` | 2 | 0 | Cách sửa đúng: chạy bằng quyền người gọi (`foreign = 0`; chỉ thấy 2/10 dòng do post-filter C1) |
| `role BYPASSRLS (etl_job)` | 180 000 | 178 136 | Đúng thiết kế cho ETL, nhưng bỏ qua RLS hoàn toàn nên phải kiểm soát và audit chặt |

  Cách sửa và kiểm thử CI cho từng đường lách trong bốn đường ở `docs/GUIDE.md` mục 2.4:
  1. **Connection pool bám session:** *Sửa:* chỉ đặt ngữ cảnh trong transaction bằng `SET LOCAL ROLE analyst` + `SELECT set_config('app.branch_id', $b, true)` (`is_local=true`), cấu hình pooler (`DISCARD ALL`/`RESET ALL` khi trả kết nối) và cấm dùng `SET` mức session ở tầng ứng dụng. *CI test:* mở 1 kết nối duy nhất (kiểm tra trùng `pg_backend_pid()`), chạy request 1 cho chi nhánh A rồi kết thúc transaction, sau đó chạy `SELECT count(*) FROM tx_branch` ở request 2 mà không set branch → assert kết quả `= 0`.
  2. **View thường (`security_invoker=false`):** *Sửa:* tạo mọi view trên bảng có RLS với `WITH (security_invoker = true)` và không để superuser làm owner của view ứng dụng. *CI test:* truy vấn catalog `pg_class` tìm mọi view (`relkind = 'v'`) trong schema ứng dụng mà thiếu `'security_invoker=true'` trong `reloptions` → assert 0 view vi phạm, kèm chạy truy vấn `SELECT count(*) FILTER (WHERE branch_id <> $b)` dưới role `analyst` trên mỗi view phải trả `0`.
  3. **Hàm `SECURITY DEFINER`:** *Sửa:* dùng mặc định `SECURITY INVOKER` cho mọi hàm truy vấn dữ liệu chi nhánh; nếu bắt buộc có hàm `SECURITY DEFINER` thì thu hồi `EXECUTE` khỏi `PUBLIC`/`analyst`, ghim `SET search_path = pg_catalog, public` và kiểm tra quyền thủ công. *CI test:* chạy `SELECT proname FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace WHERE n.nspname='public' AND p.prosecdef AND has_function_privilege('analyst', p.oid, 'EXECUTE')` → assert 0 hàm được trả về ngoài danh sách allowlist đã duyệt.
  4. **Role `BYPASSRLS` / `SUPERUSER`:** *Sửa:* role ứng dụng (`analyst`) bắt buộc `NOBYPASSRLS`, `NOSUPERUSER`; tách riêng tài khoản dịch vụ `etl_job`, gắn chủ sở hữu chịu trách nhiệm, giới hạn truy cập từ máy ETL/bastion và ghi log audit đầy đủ. *CI test:* truy vấn `pg_roles` kiểm tra `SELECT rolname FROM pg_roles WHERE (rolbypassrls OR rolsuper) AND rolname NOT IN ('postgres', 'etl_job')` trả 0 dòng, xác nhận `analyst` có `rolbypassrls = false`, và xác nhận trên `pg_class` bảng `tx_branch` bật đủ `relrowsecurity = true` và `relforcerowsecurity = true`.
- **C5.** Đọc cột `plan` của `qdrant` trong `results/branch.csv` (dòng 8, 15, 22, 29, 36, 43): với `QD_FULL_SCAN_KB = 100` (`vlab/txstore.py:253`) và vector 10 chiều float32 (`40 byte/vector`), ngưỡng `full_scan_threshold` quy đổi ra `100 × 1024 / 40 = 2 560` vector (`vlab/txstore.py:326`). Do đó ở **branch 18** (`1 864 < 2 560` điểm) và **branch 95** (`358 < 2 560` điểm), Qdrant tự chọn **`payload-index scan (exact)`** (`fill = 1,0`, `recall = 1,0000`, `p99 = 6,47–13,06 ms`); còn ở **branch 1** (`17 605 ≥ 2 560` điểm), Qdrant tự chọn **`filtered HNSW`** (`fill = 1,0`, `recall = 0,9967`, `p99 = 9,14–15,68 ms`). Cơ chế này trùng khớp hoàn toàn với luật chọn đường ở C2 (dưới ~2 560 dòng quét chính xác, trên ngưỡng thì duyệt đồ thị có lọc) nhưng được Qdrant tự động hoá nhờ payload index tạo trước khi nạp.
  - *Cơ chế bắt buộc filter `branch_id` cho Qdrant và cái giá:* Vì Qdrant không có RLS tích hợp theo transaction như Postgres, bắt buộc phải đặt một **API Gateway / Vector Proxy trung tâm** (cô lập mạng không cho client gọi thẳng Qdrant) kết hợp xác thực **JWT có claim `branch_id` ký số**: gateway tự giải mã token và chèn/ghi đè điều kiện `must: branch_id = claim` vào mọi truy vấn (fail-closed nếu thiếu claim), kèm RBAC/API key phân quyền mức collection ở Qdrant (hoặc tách collection riêng cho các chi nhánh lớn/đặc thù). **Cái giá:** thêm một tầng proxy phải vận hành, giám sát và cộng thêm 1–3 ms độ trễ; ranh giới bảo mật phụ thuộc vào độ đúng của code gateway (lộ credential Qdrant hoặc bug bỏ sót filter ở 1 route sẽ gây rò chéo toàn collection); còn nếu tách 100 collection riêng theo chi nhánh thì tăng overhead RAM/segment và phức tạp hoá sao lưu, cân bằng tải với phân bố Zipf lệch mạnh.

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
