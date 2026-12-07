# Báo cáo Lab 21: tra giao dịch tương tự trong luồng phê duyệt thẻ

Họ tên: Bùi Ngọc Hùng · MSSV: 2A202603770 · `--team`: `2A202603770`

Máy đo: Intel i5-12450H (8 nhân P/E, 12 luồng), 16 GB RAM, Windows 11 (26200), Docker Desktop (WSL2), `compose.yaml` (`d21lab-pg` vCPU 0–3, `d21lab-qdrant` vCPU 4–7, 3 GB RAM/container; đã tắt container khác). Đặt `$env:PGHOSTADDR = "127.0.0.1"` để `psycopg` nối IPv4 trực tiếp, tránh trễ IPv6 `::1` vượt `warm=3 s`.

Độ trung thực *(stdout `prepare`/`bank-prepare`; `data/paysim/paysim-stats.json`, không commit)*: Cohere `agreement@10=1,0`; PaySim 100K (`fraud_rate=0,00296`, `transfer_share=0,1924`, `legit_weight=30,094`; tuần 0→4: `0,00225 / 0,00149 / 0,00335 / 0,01881 / 0,02815`); tầng B 200K dòng / 70 021 khách (2,86 dòng/khách, chi nhánh `0,1906–0,00175`): `fraud_rate=0,00297`, `transfer_share=0,19`, `ks_log_amount=0,0053/0,0324`, `drained_share=0,4277` vs `0,4265` (legit) và `0,9798` vs `0,9755` (fraud).

## Phần A: ngân sách SLO

**A1.** Chia ngân sách 100 ms (luồng phê duyệt đồng bộ):

| Bước | ms | Lý do |
|---|---:|---|
| Mạng, TLS, API Gateway | 15 | Khứ hồi POS/switch ↔ dịch vụ gian lận |
| Feature nóng & chuẩn hoá | 15 | Đọc số dư, velocity 24h (Redis), z-score |
| Rule engine | 10 | Luật cứng: hạn mức, danh sách đen, vận tốc |
| **Tra vector** | **≤ 25 (p99)** | Tìm top-k tương tự và tính điểm kNN |
| Mô hình ML tổng hợp | 15 | Suy luận GBDT kết hợp điểm kNN |
| Quyết định & audit tối thiểu | 10 | Lưu quyết định; log chi tiết đẩy bất đồng bộ |
| Dự phòng đuôi (jitter/GC) | 10 | Hấp thụ cộng dồn đuôi khi gọi tuần tự |

Đặt SLO trên p99 vì độ trễ lệch phải (hàng đợi, khoá, checkpoint): ở 2 000 TPS, 1% đuôi là ~20 GD/s rơi sang hậu kiểm khiến gian lận lọt qua. Minh hoạ: `results/fraud.csv` (`index=none`) có `p50=14,875 ms` nhưng `p99=32,69 ms`; `results/ramp.csv` (`conc=32`) có `mean=14,65 ms` nhưng `p99=27,14 ms`.

**A2.** PaySim (`results/fraud.csv` dòng 2, `index=none`; 70 119 dòng × 10d, 1 client — *stdout `fraud`*): `p50=14,875 ms`, `p99=32,69 ms` (`catch@1%=0,8915`, `AUC=0,9796`). Ngay tại 70 119 dòng, p99 đã vượt 25 ms → cần ANN. Do exact kNN là $O(N\cdot d)$ (`0,466 ms`/1K dòng ở p99; `0,212 ms`/1K ở p50), p99 chạm 25 ms từ ~53,6K dòng, p50 từ ~117,8K dòng; ở 1M dòng lên ~466 ms (p99), ở 100M dòng lên hàng chục giây/phút → ANN bắt buộc từ ~100K dòng trở lên.

**A3.** `results/ramp.csv` (`pg-hnsw`, `ef_search=40`) & `results/ramp.png`: QPS tăng từ `conc=1` (`219,8`), `4` (`1 529,5`, `p99=4,03 ms`, `srvCPU=2,27`), `8` (`2 163,0`, `p99=7,10 ms`, `srvCPU=3,66`) tới đỉnh **`conc=16`** (`2 365,4`, `p99=12,52 ms`, `srvCPU=3,90/4`, `thr%=0`); ở `conc=32/64`, QPS đi ngang (`2 185,7 / 2 242,0`), `mean` tăng đôi (`14,65 / 28,58 ms`) và `p99` vỡ 25 ms (`27,14 / 60,54 ms`) → đầu gối ở **`conc=8–16`**. `L=X*R` khớp `conc` cả 7 mức (`1,00 / 2,00 / 3,99 / 8,00 / 15,99 / 32,02 / 64,08`, lệch <0,2%): sau bão hoà CPU, tăng `conc` chỉ kéo dài $R$. Với 2 000 TPS, 1 replica ở `conc=16` (97,5% CPU) không có biên burst/ghi/open-loop; lấy điểm trước đầu gối `conc=4` (`1 529,5` QPS, 57% CPU): $\lceil 2\,000/1\,529,5 \rceil = 2$ + 1 N+1 = **3 replica** (tối thiểu 2 quanh `conc=8`).

## Phần B: index và đánh đổi

**B1.** 6 cấu hình Cohere 100K (`results/sweep.csv`, `conc=8`, `results/pareto.png`, `results/state.json`):

| engine | `--opt` | build(s) | size(MB) | RAM(MB) | `--set` rẻ nhất ≥0,90 | recall | QPS |
|---|---|---:|---:|---:|---|---:|---:|
| `pg-hnsw` | `""` (m=16,efc=64) | 72,3 | 371,1 | 885,3 | `ef_search=20` | 0,9021 | 2 891,4 |
| `pg-vchordrq` | `""` (lists=300) | 15,2 | 394,4 | 878,3 | `probes=10` | 0,9036 | 1 980,6 |
| `pg-halfvec` | `""` (m=16,efc=64) | 69,1 | 185,6 | 890,6 | `ef_search=20` | 0,9044 | 2 825,6 |
| `qd-int8`* | `""` (int8) | 10,1 | 755,0 | 840,0 | `ef=32` | 0,9047 | 1 894,0 |
| `qd-turbo`* | `""` (bits4) | 12,1 | 367,0 | 454,6 | `ef=32` | 0,9022 | 1 813,8 |
| `qd-binary`* | `""` (1-bit) | 6,3 | 635,0 | 708,9 | _(max ef=256)_ | 0,6530 | 1 888,4 |

*\*Trên Windows, 4 tiến trình `spawn` nạp `qdrant_client` vượt `warm=3 s` nên dòng 24–38 `sweep.csv` ghi `errors=8`, `server_cores=1,27–2,31`; QPS Qdrant hụt ~1 s đầu cửa sổ 8 s. `qd-binary` (`oversampling=2,0`) chạm trần recall 0,6530.*

VectorChord build nhanh **4,76×** HNSW (`15,2` vs `72,3 s`) nhờ k-means + RaBitQ song song, đổi lại QPS thấp hơn **31,5%** tại recall ~0,903 (`1 980,6` vs `2 891,4`), `p99` cao hơn (`8,54` vs `5,33 ms`), size `394,4 MB` và rủi ro trôi tâm cụm. `halfvec` giảm size **50,0%** (`371,1 → 185,6 MB`, float16). Theo B2 (≥7–10%), chênh lệch QPS với `pg-hnsw` ở `ef=20–80` (-2,3% đến +8%) còn trong/sát nhiễu, nhưng cùng chiều cao hơn ở cả 4 mức `ef ≥ 40` (`sweep.csv` dòng 20–23 vs 4–7) và chạm ngưỡng tin cậy (~9,8–9,9%) ở `ef=160` (`967,1` vs `880,9`) và `320` (`576,0` vs `523,9`) nhờ giảm nửa băng thông và tăng mật độ nút trên trang 8 KB.

**B2.** 3 lần lặp `pg-hnsw, ef_search=40` (`sweep.csv` dòng 8–10): `QPS = 2 129,5 / 2 187,9 / 2 196,1` (TB `2 171,2`, SD `36,3`, biên độ `3,1%`; gồm dòng 4 `2 087,0` là `5,1%`), `recall = 0,9534` (`0` lệch). Ngưỡng khác biệt QPS đáng tin (2–3× nhiễu): **≥ 7–10%**.

**B3.** PaySim (`results/fraud.csv`; 70 119 dòng, 9 526 truy vấn / 4 526 gian lận — *stdout `fraud`*; HNSW 3 lần build):

| index | build / setting | recall@10 | fill | catch@1% | AUC | p99(ms) |
|---|---|---:|---:|---:|---:|---:|
| `none` | exact (dòng 2) | 1,0000 | 1,0000 | 0,8915 | 0,9796 | 32,69 |
| `hnsw` | m=16,efc=64 · `ef=5` (d3/8/13) | 0,4744–0,4897 | 0,5004–0,5006 | 0,8546/0,8809/0,8891 | 0,9549–0,9678 | 4,78–9,48 |
| `hnsw` | m=16,efc=64 · `ef=40` (d6/11/16) | 0,9478–0,9754 | 1,0000 | 0,8646/0,8867/0,8880 | 0,9746–0,9795 | 4,19–8,51 |
| `hnsw` | m=16,efc=64 · `ef=100` (d7/12/17) | 0,9593–0,9776 | 1,0000 | 0,8745/0,8884/0,8924 | 0,9777–0,9795 | 5,87–7,60 |
| `hnsw` | m=4,efc=16 · `ef=5` (d18/22/26) | 0,3548–0,4594 | 0,5001–0,5006 | 0,8230/0,8659/0,8760 | 0,9532–0,9609 | 5,01–6,79 |
| `hnsw` | m=4,efc=16 · `ef=40` (d21/25/29) | 0,6826–0,8712 | 1,0000 | 0,8495/0,8873/0,8911 | 0,9741–0,9785 | 4,59–10,03 |
| `ivfflat` | lists=265 · `probes=1` (d30) | 0,8776 | 0,9979 | 0,8902 | 0,9787 | 4,96 |
| `ivfflat` | lists=265 · `probes=4` (d32) | 0,9982 | 1,0000 | 0,8915 | 0,9796 | 5,74 |

- **B3a:** `fill < 1` ở `ef_search=5` (`0,5001–0,5006`, chặn ở 5 < `k=10`) và `ivfflat.probes=1` (`0,9979`, cụm nhỏ <10 điểm); không có exception SQL. Metric production: `result_fill_ratio = returned_rows / k` (cảnh báo khi tỉ lệ thiếu >0,1%).
- **B3b:** *(i) `m=16, ef=5`*: recall tụt ~52 pp (`0,4826`) do cắt `fill≈0,50`, nhưng `catch@1%` chỉ giảm TB 1,66 pp (`0,8749`) vì trọng số $w=1/(d+0,001)$ (`vlab/bank.py:227`) bị chi phối bởi hàng xóm gần trong cụm rút cạn tài khoản (`drained_share_fraud=0,9755` của PaySim — *stdout `bank-prepare`*, `vlab/bank.py:173`). *(ii) `m=4, efc=16` (`ef=40`, `fill=1,0`)*: dao động giữa các lần build rất rộng (`recall 0,6826–0,8712`, `catch 0,8495–0,8911`, trải `0,0416` > chênh TB giữa `m=16` [`0,8798`] và `m=4` [`0,8760`]). Recall theo khoảng cách không phân biệt hạng nào mất; lần build 3 của cả `m=16` và `m=4` đều thấp nhất, phản ánh độ nhạy với hạt giống đồ thị (khác `IVFFlat probes=4` ổn định `0,8915`). → Đặt SLO trên **cả hai**: `recall@k` + `fill` (kiểm tức thì sau build) và `catch@FPR` (offline/shadow).
- **B3c:** Exact vỡ p99 (`32,69 ms`), ANN (`IVFFlat probes=4`: `5,74 ms`, nhanh 5,7×, giữ nguyên catch) lọt 25 ms. Ở 100M dòng (~1 426×), exact quét ≥ 4–307 GB/truy vấn → ANN bắt buộc.
- **B3d:** Gian lận PaySim tăng >12× tuần 0→4 (`0,00225 → 0,02815`, *stdout `bank-prepare`/`paysim-stats.json`*) → bộ nhớ cũ làm tụt catch âm thầm → gắn `insert_lag_p99 ≤ 2 s` và retrain IVF định kỳ.

## Phần C: lọc theo chi nhánh và RLS

`results/branch.csv` (180K dòng, 300 truy vấn *stdout `branch`*; `k=10, ef=40`, 2 lần chạy):

| chi nhánh (tỉ lệ) | chế độ | fill | recall | p99 (ms) | `foreign` | `plan` |
|---|---|---:|---:|---:|---:|---|
| Branch 1 (9,78%, 17 605) | `post-filter` / `rls` | 0,391 | 0,3700 | 2,83–4,73 / 19,56–21,17 | 0 | `HNSW index scan` |
| Branch 1 (9,78%) | `iter-strict` / `rls-iter` | 1,000 | 0,9013 | 4,31–5,51 / 14,77–17,58 | 0 | `HNSW index scan` |
| Branch 1 (9,78%) | `iterative-relaxed` | 1,000 | 0,9070 | 13,01 / 4,05 | 0 | `HNSW index scan` |
| Branch 1 (9,78%) | `exact-btree` | 1,000 | 1,0000 | 18,28 / 19,48 | 0 | `btree bitmap + sort` |
| Branch 1 (9,78%) | `qdrant` | 1,000 | 0,9967 | 15,68 / 9,14 | 0 | `filtered HNSW (17605≥2560)` |
| Branch 18 (1,04%, 1 864) | `post-filter` / `rls` | 0,043 | 0,0430 | 4,79–7,13 / 17,42–23,07 | 0 | `HNSW index scan` |
| Branch 18 (1,04%) | `iter-strict` / `rls-iter` | 1,000 | 0,8863 | 26,05–28,25 / 38,07–40,89 | 0 | `HNSW index scan` |
| Branch 18 (1,04%) | `iterative-relaxed` | 1,000 | 0,9263 | 19,54 / 14,89 | 0 | `HNSW index scan` |
| Branch 18 (1,04%) | `exact-btree` | 1,000 | 1,0000 | 7,12 / 10,03 | 0 | `btree bitmap + sort` |
| Branch 18 (1,04%) | `qdrant` | 1,000 | 1,0000 | 13,06 / 10,00 | 0 | `payload exact (1864<2560)` |
| Branch 95 (0,20%, 358) | PG không RLS (4 chế độ) | 1,000 | 1,0000 | 2,53–7,28 | 0 | `btree bitmap + sort` |
| Branch 95 (0,20%) | `rls` / `rls-iterative` | 1,000 | 1,0000 | 10,56–27,13 | 0 | `btree bitmap + sort` |
| Branch 95 (0,20%) | `qdrant` | 1,000 | 1,0000 | 13,04 / 6,47 | 0 | `payload exact (358<2560)` |

- **C1:** Kỳ vọng `40 × share / 10`: branch 1 (`0,391` vs `0,391`, dòng 2, 6), branch 18 (`0,0416` vs `0,043`, dòng 9, 13), branch 95 đạt `1,000` (dòng 16, 20) do planner chọn `btree`. Ở chi nhánh 1%, giao dịch viên thấy TB `0,43/10` dòng (đa số trống). Chỉ kiểm `foreign=0` báo đạt giả → phải kiểm kèm `fill` và `recall`.
- **C2:** Chi nhánh 0,20% chọn `btree bitmap + sort` (`recall=1,0`). Ở 10%, `exact-btree` tốn `18,28–19,48 ms` (gấp `3,3–4,5×` `iterative-strict`, cùng lượt là `4,25×` và `3,54×`); ở 1%, `exact-btree` (`7,12–10,03 ms`, `1,0`) thắng `iterative-strict`. *Luật (10d):* <~2 500 dòng dùng `btree + exact`; ≥2 500 dùng HNSW + `iterative_scan` (ngưỡng giảm khi tăng chiều).
- **C3:** Ở branch 18, `iterative-relaxed` nâng `recall` (`0,8863 → 0,9263`) và giảm `p99` (`26,05–28,25 → 14,89–19,54 ms`). *Cơ chế pgvector:* `strict_order` ép khoảng cách tăng nghiêm ngặt nên **loại bỏ** dòng gần tìm thấy muộn → giảm recall, quét thêm và sớm chạm `hnsw.max_scan_tuples` (20 000). `relaxed_order` giữ lại nhưng lệch thứ tự, buộc bọc `WITH c AS MATERIALIZED (...) SELECT ... ORDER BY d + 0` (`vlab/txstore.py:148-151`, `+0` ép PG 17+ sort); quên sẽ trả sai thứ tự top-k.
- **C4:** 8/8 phép thử `leak` (`results/leak-20261207-174653.json`) đều `pass: true`:

| phép thử | thấy | lạ | ý nghĩa |
|---|---:|---:|---|
| `analyst + SET LOCAL branch` | 1 864 | 0 | An toàn: đúng chi nhánh 18 |
| `analyst, quên đặt branch` | 0 | 0 | Fail-closed → 0 dòng |
| `pool: SET (session), sau quên` | 17 605 | 17 605 | Rò chéo: bám session trên pool |
| `view superuser (invoker=false)` | 180 000 | 178 136 | Rò toàn bảng: quyền owner |
| `view security_invoker=true` | 1 864 | 0 | Sửa đúng: quyền người gọi |
| `hàm SECURITY DEFINER` | 10 | 8 | Rò chéo top-k: quyền owner |
| `hàm SECURITY INVOKER` | 2 | 0 | Sửa đúng (`foreign=0`; 2 dòng do C1) |
| `role BYPASSRLS (etl_job)` | 180 000 | 178 136 | Cho ETL, cần kiểm soát & audit |

  *Sửa & CI 4 đường lách:* (1) **Pool:** `SET LOCAL ROLE analyst` + `set_config(..., true)` trong transaction, pooler `DISCARD ALL`; *CI:* cùng 1 `pg_backend_pid()`, request 2 bỏ `set_config` phải thấy `0` dòng. (2) **View:** `WITH (security_invoker=true)`; *CI:* quét `pg_class` assert 0 view thiếu `security_invoker=true` và `foreign=0`. (3) **`SECURITY DEFINER`:** dùng `INVOKER`; *CI:* quét `pg_proc` assert 0 hàm `prosecdef=true` ngoài allowlist mà `analyst` được `EXECUTE`. (4) **`BYPASSRLS`:** `analyst` dùng `NOBYPASSRLS`, tách `etl_job`; *CI:* quét `pg_roles` assert chỉ `postgres`/`etl_job` có `rolbypassrls`/`rolsuper` và `pg_class` bật đủ `relrowsecurity` + `relforcerowsecurity`.
- **C5:** `QD_FULL_SCAN_KB=100` (`vlab/txstore.py:253, 326`) ≈ 2 560 vector: branch 18 (`1 864`) và 95 (`358`) chạy `payload-index exact` (`1,0`), branch 1 (`17 605`) chạy `filtered HNSW` (`0,9967`), khớp luật C2. Bắt buộc filter Qdrant qua **API Gateway cô lập mạng** đọc **JWT claim `branch_id`** và ép chèn `must: branch_id` (fail-closed) + RBAC; giá: +1–3 ms trễ, bảo mật phụ thuộc proxy, tách 100 collection đội RAM và lệch tải Zipf.

## Phần D: cuộc đua giờ cao điểm

Lượt tốt nhất (`results/leaderboard.csv` dòng 2; `results/race-2A202603770-pg-halfvec-20261207-183009.json`; 1/3 lượt, `slo_met=True`): `team=2A202603770`, `engine=pg-halfvec`, `build=m=16,ef_construction=40`, `params=ef_search=30`, **`score/qps = 2 590,2`**, `p99 = 12,04 ms`, `recall = 0,9259`, `ghosts = 0`, `errors = 0`, `size = 185,6 MB`, `mem = 1 032,2 MB` — khớp `submission/race-config.json`.

`insert_lag_p99_s`: `0,188 s` · `erasure_lag_p99_s`: `0,175 s` · `write_ratio`: `0,996` (`2995/3000`, `239/240`).

Năm câu giải thích (dẫn số Phần A–C):
1. Theo A3 (`ramp.csv`), tại `conc=16` Postgres đã ở đỉnh đầu gối (`srvCPU=3,90/4`, `p99=12,52 ms`), nên chọn `ef_search < 40` để chừa CPU cho ghi `+50/s` và xoá `4 khách/s`, giữ `p99 = 12,04 ≤ 25 ms`.
2. Theo B1–B2 (`sweep.csv`), chọn `pg-halfvec` thay `pg-hnsw` vì **giảm 50% size index** (`185,6` vs `371,1 MB`, nhẹ cache/WAL khi QPS vùng `ef=20–40` còn trong nhiễu B2), nhanh hơn `pg-vchordrq` 42,7% ở recall ~0,904 và tránh `errors=8` của Qdrant trên Windows.
3. Theo B2 (`sweep.csv`, nhiễu QPS 3,1%) và B3 (`fraud.csv`, dao động giữa các lần build HNSW; ngay trên Cohere cùng `ef=30`, `churn-pg-halfvec-20261207-182410.json` và `race` cũng lệch `0,9278` vs `0,9259`), chọn `ef_search=30` thay vì sát ngưỡng `20` (`0,9044`) để dư +2,6 pp khi giảng viên chạy lại.
4. Theo B1 (`sweep.csv`), build `pg-halfvec` `efc=64` (`69,1 s`) chậm 4,5× `pg-vchordrq` (`15,2 s`), cảnh báo chi phí chèn HNSW dưới tải ghi `+50/s`; dượt `churn --conc 16` (`results/churn-*.json`) cho thấy `m=20, efc=48` trượt (`7,20–9,37 s`), còn `efc=64` (`1,608 / 1,440 / 0,248 s` ở `ef=26/28/30`) có biến gây nhiễu bởi `ef_search` và thứ tự chạy nên chưa tách rạch ròi tác động của `efc` (ở cùng `ef=30`, cả `efc=64` [`0,248 s`] và `efc=40` [`0,180–0,188 s`] đều thấp xa 2 s); chọn `m=16, efc=40` vì cho `insert_lag_p99` ổn định `0,180–0,201 s` cả 3 lần gồm lượt `race` (`0,188 s`).
5. Theo Phần C (`branch.csv`, `leak-20261207-174653.json`), giữ vector trong Postgres kế thừa trực tiếp RLS (`FORCE`, `SET LOCAL`) và giao dịch ACID (`ghosts=0`) mà không thêm hệ thống thứ hai.

## Phần E: memo kiến trúc cho hội đồng rủi ro (tối đa 1 trang)

**Lựa chọn:** **pgvector (`pg-halfvec`) trong PostgreSQL sẵn có** (`btree + exact` cho chi nhánh <~2 500 dòng; `HNSW + iterative_scan` cho chi nhánh lớn; *tổ hợp `RLS + relaxed_order` cần đo bổ sung trước production*).

1. **Số đo:** Lượt đua `conc=16`, ghi `+50/s`, xoá `4 khách/s` (`results/race-2A202603770-pg-halfvec-20261207-183009.json`): **`2 590,2` QPS**, **`p99=12,04 ms`**, **`recall=0,9259`**, **`insert_lag_p99=0,188 s`**, `0 ghost`, `0 lỗi`, index `185,6 MB`. PaySim (`results/fraud.csv`): exact vỡ p99 (`32,69 ms`, `catch=0,8915`); HNSW `m=16, ef=40` đạt `0,8646–0,8880` (`4,19–8,51 ms`). Chi nhánh 1% (`results/branch.csv`, branch 18): `rls` sụt `fill=0,043`; không RLS, `iterative-relaxed` đạt `fill=1,0`, `recall=0,9263` (`14,89–19,54 ms`) và `exact-btree` đạt `1,0` (`7,12–10,03 ms`).
2. **Cô lập chi nhánh:** `FORCE RLS` fail-closed trên `app.branch_id`, `analyst` (`NOBYPASSRLS`) và `SET LOCAL`; 8 phép thử (`results/leak-20261207-174653.json`) xác nhận 4 đường rò và các đường sửa (`foreign=0`). *Rủi ro & chi phí:* `SET` session, view/hàm mới, `etl_job` (chặn bằng CI C4); overhead transaction/`SET LOCAL` đẩy `rls-iterative` (`strict`, `recall=0,8863`) lên `38,07–40,89 ms` ở branch 18 và `26,21 ms` ở branch 95 (dòng 21), còn `rls` ở branch 95 chạm `27,13 ms` (dòng 41) dù dùng `btree` → cần gộp transaction và kiểm tải tổ hợp `RLS + relaxed_order` (chưa đo trong lab).
3. **Dữ liệu nhạy cảm & quyền xoá:** Theo **Luật 91/2025/QH15** và **NĐ 356/2025/NĐ-CP** (NĐ 13/2023 hết hiệu lực 01/01/2026), lịch sử giao dịch là dữ liệu nhạy cảm (NĐ 356 Đ4.1.k, Đ4.2); vector gắn `customer_id` qua lineage chưa khử nhận dạng (Luật 91 Đ2.1, Đ12.1). Khi khách yêu cầu xoá (Đ4.1.d, Đ14.1), `DELETE` theo `customer_id`: `erasure_lag_p99=0,175 s` (`0 ghost`) << 20 ngày (NĐ 356 Đ5.4) → nút thắt là quy trình xác minh/đồng bộ. Về dọn đĩa (`results/churn-*.json`): các lượt `VACUUM` dọn sạch `dead_rows → 0` trên `pg-halfvec` mất `19,58–53,23 s` (restore `37,11–83,10 s`), còn các lượt nhanh (`0,43–0,62 s` `halfvec`; `0,17–0,18 s` `vchordrq`) đều sót `238–656` dòng chết (`stats_after_maintenance.dead_rows > 0`) do `xmin` horizon chặn thu hồi (chưa có lượt `vchordrq` dọn sạch để so). Để xoá an toàn (Đ14.3; báo lộ 72h Đ23.1, NĐ 356 Đ8), phải chặn giao dịch giữ `xmin` dài, `autovacuum` chặt, mã hoá và xoay vòng backup. Với ngoại lệ lưu trữ/phòng chống tội phạm (Đ14.2, Đ19.1.b; thông báo Đ14.5; pháp chế đối chiếu luật chuyên ngành), **xoá vector khỏi bảng online** và cách ly hồ sơ gốc sang kho hạn chế truy cập.
4. **Vận hành TT 09/2020/TT-NHNN** *(xác minh sửa đổi sau 2020)*: Xếp **Cấp độ 3** vì luồng phê duyệt thẻ phục vụ 24/7 không ngừng ngoài kế hoạch (Đ5.4.c) và hệ thống nhiều thành phần kế thừa cấp cao nhất (Đ5.7; Cấp 4 nếu ≥10M khách, Đ5.5.b). Xếp vector là **Thông tin cá nhân** (Đ4.3) và kiến nghị quy định nội bộ xếp **Thông tin bí mật** (Đ4.4: hạn chế tiếp cận do gắn `customer_id` và nhãn gian lận) → mã hoá khi lưu (Đ8.3) + DLP (Đ8.4). Kế thừa Postgres: sao lưu 24h / DR ≤4h (Đ22, Đ49–52), log 3 tháng/1 năm không tự xoá (Đ26), tài khoản dịch vụ có chủ sở hữu & quyền tối thiểu `etl_job`/`analyst` (Đ28, Đ30), kiểm thử an toàn (Đ37, Đ42). Thêm Qdrant buộc thẩm định lại Cấp 3/4, dựng proxy ép filter và nhân đôi sao lưu/kiểm toán.
5. **Rollback (Đ41):** Mục tiêu vận hành *(chưa đo trực tiếp)*: bật kill-switch ngắt bước tra vector **<1 phút**; dựng index song song, giữ bản cũ hết canary để quay lại **<5 phút** *(build lại `pg-halfvec` quy mô lab mất `55,5 s`, `results/state.json`)*.
6. **Giới hạn bằng chứng:** PaySim mô phỏng; Cohere 100K là văn bản 768d nằm gọn RAM (~1 GB, khác trăm triệu giao dịch tràn đĩa); tải **closed-loop** (đánh giá thấp p99) trên máy Windows (Docker/WSL2 ghim vCPU trên CPU hybrid P/E i5-12450H, bão hoà `3,98/4` lõi ở lượt race); tổ hợp `RLS + relaxed_order` và rollback chưa đo trong lab.

## Ghi chú dùng AI

- **Claude Code:** đọc repo, lập hướng dẫn từng bước (CP0–CP4), kiểm tra chéo số liệu `results/` với `REPORT.md`, rà soát độ dài và tính nhất quán lập luận.
- **Antigravity:** chạy lệnh môi trường/đo đạc trên PowerShell, gỡ lỗi Windows (`PGHOSTADDR=127.0.0.1`, phân tích `errors=8/16` của `qdrant_client`), tổng hợp bảng và biên tập/rút gọn `submission/REPORT.md`.
- **Tự kiểm & quyết định của học viên:** Mọi tệp trong `results/` do `lab.py` sinh nguyên bản (14 tệp frozen nguyên vẹn); học viên đối chiếu số liệu, tự chọn cấu hình đua từ bảng `churn --conc 16`, kiến trúc `pgvector` trong Postgres, phân loại Cấp độ 3 / Thông tin bí mật (TT 09/2020) và chính sách cách ly ngoại lệ lưu trữ (Luật 91/2025, NĐ 356/2025), rồi xác nhận bằng `python -m labkit`.
