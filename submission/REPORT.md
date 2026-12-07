# Báo cáo Lab 21: tra giao dịch tương tự trong luồng phê duyệt thẻ

Họ tên: Bùi Ngọc Hùng · MSSV/`--team`: `2A202603770` · Intel i5-12450H (8 nhân P/E, 12 luồng), 16 GB RAM, Windows 11 (26200), Docker/WSL2, `compose.yaml` (`pg` vCPU 0–3, `qdrant` vCPU 4–7, 3 GB/container; tắt container khác; `PGHOSTADDR=127.0.0.1` tránh IPv6 `::1` vượt `warm=3 s`).

Độ trung thực *(stdout `prepare`/`bank-prepare`; `data/paysim/paysim-stats.json`, không commit)*: Cohere `agreement@10=1,0`; PaySim 100K (`fraud_rate=0,00296`, `transfer_share=0,1924`, `legit_weight=30,094`; tuần 0→4: `0,00225/0,00149/0,00335/0,01881/0,02815`); tầng B 200K/70 021 khách (2,86 dòng/khách, chi nhánh `0,00175–0,1906`): `fraud_rate=0,00297`, `transfer_share=0,19`, `ks_log_amount=0,0053/0,0324`, `drained_share` (sinh/PaySim) `0,4277/0,4265` (legit), `0,9798/0,9755` (fraud).

## Phần A: ngân sách SLO

**A1.** Ngân sách 100 ms (phê duyệt đồng bộ):

| Bước | ms | Lý do |
|---|---:|---|
| Mạng, TLS, API Gateway / Feature nóng | 15 / 15 | Khứ hồi POS/switch / Đọc số dư, velocity 24h (Redis), z-score |
| Rule engine / **Tra vector** | 10 / **≤25 (p99)** | Luật cứng (hạn mức, blacklist) / Tìm top-k & tính điểm kNN |
| Mô hình ML / Quyết định & audit / Dự phòng | 15 / 10 / 10 | GBDT+kNN / Lưu quyết định (log đẩy bất đồng bộ) / Jitter, GC |

Đặt SLO trên p99 vì phân phối lệch phải (hàng đợi, khoá): ở 2 000 TPS, 1% đuôi là ~20 GD/s rơi sang hậu kiểm, dễ lọt gian lận. Minh hoạ: `results/fraud.csv` (`none`) `p50=14,875` vs `p99=32,69 ms`; `results/ramp.csv` (`conc=32`) `mean=14,65` vs `p99=27,14 ms`.

**A2.** PaySim (`results/fraud.csv` d2, `index=none`; 70 119 dòng×10d, 1 client — *stdout `fraud`*): `p50=14,875 ms`, `p99=32,69 ms` (`catch@1%=0,8915`, `AUC=0,9796`). Ngay ở 70 119 dòng, p99 vượt 25 ms → cần ANN. Do exact kNN là O(N·d) (`0,466 ms`/1K dòng p99; `0,212 ms`/1K p50), p99 chạm 25 ms từ **~53,6K dòng** (p50 từ ~117,8K); ở 1M dòng ~466 ms, 100M dòng hàng chục giây/phút → theo SLO p99 ≤ 25 ms, ANN bắt buộc từ **~50–55K dòng** (sớm hơn khi tải đồng thời).

**A3.** `results/ramp.csv` (`pg-hnsw`, `ef_search=40`) & `results/ramp.png`: QPS tăng từ `conc=1` (`219,8`), `4` (`1 529,5`, `p99=4,03 ms`, `srvCPU=2,27`), `8` (`2 163,0`, `p99=7,10 ms`, `srvCPU=3,66`) tới đỉnh **`conc=16`** (`2 365,4`, `p99=12,52 ms`, `srvCPU=3,90/4`, `thr%=0`); ở `conc=32/64` QPS đi ngang (`2 185,7/2 242,0`), `mean` tăng đôi (`14,65/28,58 ms`), `p99` vỡ 25 ms (`27,14/60,54 ms`) → đầu gối **`conc=8–16`**. `L=X*R` khớp `conc` cả 7 mức (`1,00/2,00/3,99/8,00/15,99/32,02/64,08`, lệch <0,2%): sau bão hoà CPU, tăng `conc` chỉ kéo dài R. Với 2 000 TPS, 1 replica ở `conc=16` (97,5% CPU) không chịu được burst/ghi/open-loop; lấy `conc=4` (`1 529,5` QPS, 57% CPU): ⌈2 000/1 529,5⌉ = 2 + 1 N+1 = **3 replica** (tối thiểu 2 quanh `conc=8`).

## Phần B: index và đánh đổi

**B1.** 6 cấu hình Cohere 100K (`results/sweep.csv`, `conc=8`, `pareto.png`, `state.json`):

| engine | `--opt` | build(s) | size(MB) | RAM(MB) | `--set` ≥0,90 | recall | QPS |
|---|---|---:|---:|---:|---|---:|---:|
| `pg-hnsw` | `""` (m16,e64) | 72,3 | 371,1 | 885,3 | `ef_search=20` | 0,9021 | 2 891,4 |
| `pg-vchordrq` | `""` (lists=300) | 15,2 | 394,4 | 878,3 | `probes=10` | 0,9036 | 1 980,6 |
| `pg-halfvec` | `""` (m16,e64) | 69,1 | 185,6 | 890,6 | `ef_search=20` | 0,9044 | 2 825,6 |
| `qd-int8` | `""` (int8) | 10,1 | 755,0 | 840,0 | `ef=32` | 0,9047 | 1 894,0 |
| `qd-turbo` | `""` (bits4) | 12,1 | 367,0 | 454,6 | `ef=32` | 0,9022 | 1 813,8 |
| `qd-binary` | `""` (1-bit) | 6,3 | 635,0 | 708,9 | max `ef=256` | 0,6530 | 1 888,4 |

*(Qdrant trên Windows: 4 tiến trình `spawn` nạp `qdrant_client` vượt `warm=3 s` nên d24–38 `sweep.csv` có `errors=8`, `server_cores=1,27–2,31`; QPS hụt ~1 s/8 s. `qd-binary` với `oversampling=2,0` chạm trần recall 0,6530.)*

VectorChord build nhanh **4,76×** HNSW (`15,2` vs `72,3 s`), đổi lại QPS thấp **31,5%** tại recall ~0,903 (`1 980,6` vs `2 891,4`), `p99` `8,54` vs `5,33 ms`, size `394,4 MB`, rủi ro trôi tâm cụm. `halfvec` giảm **50,0%** size (`371,1→185,6 MB`, float16); theo B2 (≥7–10%), QPS ở `ef=20–80` (-2,3%..+8%) trong/sát nhiễu nhưng cao hơn cùng chiều ở cả 4 mức `ef≥40` (d20–23 vs d4–7) và đạt ngưỡng (~9,8–9,9%) ở `ef=160/320` (`967,1/576,0` vs `880,9/523,9`) nhờ tăng mật độ trang 8 KB.

**B2.** 3 lần lặp `pg-hnsw, ef_search=40` (`sweep.csv` d8–10): `QPS=2 129,5 / 2 187,9 / 2 196,1` (TB `2 171,2`, SD `36,3`, biên độ `3,1%`; gồm d4 `2 087,0` là `5,1%`), `recall=0,9534` (`0` lệch). Ngưỡng khác biệt QPS đáng tin (2–3× nhiễu): **≥ 7–10%**.

**B3.** PaySim (`results/fraud.csv`; 70 119 dòng, 9 526 truy vấn / 4 526 gian lận — *stdout `fraud`*; HNSW 3 lần build):

| index | setting (dòng) | recall@10 | fill | catch@1% | AUC | p99(ms) |
|---|---|---:|---:|---:|---:|---:|
| `none` | exact (d2) | 1,0000 | 1,0000 | 0,8915 | 0,9796 | 32,69 |
| `hnsw` | m16,e64 ef=5 (d3,8,13) | 0,4744..0,4897 | 0,5004..0,5006 | 0,8546/0,8809/0,8891 | 0,9549..0,9678 | 4,78..9,48 |
| `hnsw` | m16,e64 ef=40 (d6,11,16) | 0,9478..0,9754 | 1,0000 | 0,8646/0,8867/0,8880 | 0,9746..0,9795 | 4,19..8,51 |
| `hnsw` | m16,e64 ef=100 (d7,12,17) | 0,9593..0,9776 | 1,0000 | 0,8745/0,8884/0,8924 | 0,9777..0,9795 | 5,87..7,60 |
| `hnsw` | m4,e16 ef=5 (d18,22,26) | 0,3548..0,4594 | 0,5001..0,5006 | 0,8230/0,8659/0,8760 | 0,9532..0,9609 | 5,01..6,79 |
| `hnsw` | m4,e16 ef=40 (d21,25,29) | 0,6826..0,8712 | 1,0000 | 0,8495/0,8873/0,8911 | 0,9741..0,9785 | 4,59..10,03 |
| `ivfflat` | lists=265 p=1/4 (d30,32) | 0,8776/0,9982 | 0,9979/1,0 | 0,8902/0,8915 | 0,9787/0,9796 | 4,96/5,74 |

- **B3a:** `fill<1` ở `ef_search=5` (`0,5001–0,5006`, chặn 5<`k=10`) và `ivfflat.probes=1` (`0,9979`, cụm <10 điểm); không có exception SQL. Metric: `result_fill_ratio=returned_rows/k` (cảnh báo thiếu >0,1%).
- **B3b:** *(i) `m=16,ef=5`*: recall tụt ~52 pp (`0,4826`) do cắt `fill≈0,50`, nhưng `catch@1%` chỉ giảm TB 1,66 pp (`0,8749`) nhờ w=1/(d+0,001) (`vlab/bank.py:227`) bị chi phối bởi hàng xóm gần trong cụm rút cạn (`drained_share_fraud=0,9755` của PaySim — *stdout `bank-prepare`*, `vlab/bank.py:173`). *(ii) `m=4,efc=16` (`ef=40`, `fill=1,0`)*: dao động giữa các lần build rộng (`recall 0,6826–0,8712`, `catch 0,8495–0,8911`, trải `0,0416` > chênh TB `m=16` [`0,8798`] vs `m=4` [`0,8760`]). Recall khoảng cách không chỉ rõ hạng mất; build 3 của cả `m=16` và `m=4` thấp nhất (nhạy hạt giống HNSW, khác `IVFFlat p=4` ổn định `0,8915`). → Đặt SLO trên **cả hai**: `recall@k`+`fill` (tức thì) và `catch@FPR` (offline/shadow).
- **B3c–d:** Exact vỡ p99 (`32,69 ms`), ANN (`IVFFlat p=4`: `5,74 ms`, nhanh 5,7×, giữ catch) lọt 25 ms; ở 100M dòng (~1 426×), exact quét ≥4–307 GB/truy vấn → ANN bắt buộc. Tỉ lệ gian lận PaySim tăng >12× tuần 0→4 (`0,00225→0,02815`, *stdout `bank-prepare`/`paysim-stats.json`*) → bộ nhớ cũ làm tụt catch âm thầm → cần `insert_lag_p99≤2 s`; với HNSW (`pg-halfvec`) theo dõi định kỳ `recall@k`/`catch@FPR`, dòng chết/phình đồ thị (`VACUUM`, `REINDEX CONCURRENTLY`; chỉ IVF mới cần retrain tâm cụm).

## Phần C: lọc theo chi nhánh và RLS

`results/branch.csv` (180K dòng, 300 truy vấn *stdout `branch`*; `k=10,ef=40`, 2 lần; B1=17 605 / B18=1 864 / B95=358 dòng):

| chi nhánh | chế độ | fill | recall | p99 (ms) | lạ | plan |
|---|---|---:|---:|---:|---:|---|
| B1 (9,78%) | post-filter / rls | 0,391 | 0,3700 | 2,83..4,73 / 19,56..21,17 | 0 | HNSW |
| B1 (9,78%) | iter-strict / rls-it | 1,000 | 0,9013 | 4,31..5,51 / 14,77..17,58 | 0 | HNSW |
| B1 (9,78%) | iter-rel / exact-bt | 1,000 | 0,907/1,0 | 4,05..13,01 / 18,28..19,48 | 0 | HNSW/btree |
| B1 (9,78%) | qdrant | 1,000 | 0,9967 | 9,14..15,68 | 0 | filtered HNSW |
| B18 (1,04%) | post-filter / rls | 0,043 | 0,0430 | 4,79..7,13 / 17,42..23,07 | 0 | HNSW |
| B18 (1,04%) | iter-strict / rls-it | 1,000 | 0,8863 | 26,05..28,25 / 38,07..40,89 | 0 | HNSW |
| B18 (1,04%) | iter-rel / exact-bt | 1,000 | 0,9263/1,0 | 14,89..19,54 / 7,12..10,03 | 0 | HNSW/btree |
| B18 (1,04%) | qdrant | 1,000 | 1,0000 | 10,00..13,06 | 0 | payload exact |
| B95 (0,20%) | PG(4)/rls/rls-it/qd | 1,000 | 1,0000 | 2,5..7,3/18,6..27,1/10,6..26,2/6,5..13,0 | 0 | btree/payload |

- **C1:** Kỳ vọng `40×share/10`: B1 (`0,391` vs `0,391`, d2,6), B18 (`0,0416` vs `0,043`, d9,13), B95 đạt `1,000` (d16,20) do planner chọn `btree`. Ở chi nhánh 1%, giao dịch viên thấy TB `0,43/10` dòng (đa số trống). Chỉ kiểm `foreign=0` báo đạt giả → phải kiểm kèm `fill` và `recall`.
- **C2:** Chi nhánh 0,20% chọn `btree bitmap + sort` (`recall=1,0`). Ở 10%, `exact-btree` tốn `18,28–19,48 ms` (gấp `3,3–4,5×` `iter-strict`, cùng lượt `4,25×` và `3,54×`); ở 1%, `exact-btree` (`7,12–10,03 ms`, `1,0`) thắng `iter-strict`. *Luật (10d):* giao điểm Postgres nằm giữa `1 864` (exact thắng) và `17 605` dòng (HNSW thắng); tạm chọn ngưỡng thận trọng **~2 500 dòng** (mượn mốc `100 KB` Qdrant, *chưa đo trên Postgres*, giảm khi tăng chiều): <~2 500 dùng `btree+exact`, ≥2 500 dùng HNSW+`iterative_scan`.
- **C3:** Ở B18, `iter-relaxed` nâng `recall` (`0,8863→0,9263`) và giảm `p99` (`26,05–28,25→14,89–19,54 ms`). *Cơ chế pgvector:* `strict_order` ép khoảng cách tăng chặt nên **loại bỏ** dòng gần tìm thấy muộn → giảm recall, quét thêm và sớm chạm `hnsw.max_scan_tuples` (20 000). `relaxed_order` giữ lại nhưng lệch thứ tự, buộc bọc `WITH c AS MATERIALIZED (...) SELECT ... ORDER BY d+0` (`vlab/txstore.py:148-151`, `+0` ép PG 17+ sort); quên sẽ trả sai thứ tự top-k.
- **C4:** 8/8 phép thử `leak` (`results/leak-20261207-174653.json`) đều `pass: true`:

| phép thử | thấy | lạ | ý nghĩa |
|---|---:|---:|---|
| `analyst+SET LOCAL` / quên branch | 1864/0 | 0/0 | An toàn đúng B18 / Fail-closed → 0 dòng |
| `pool: SET (session), sau quên` | 17605 | 17605 | Rò chéo: bám session trên connection |
| `view superuser (inv=false)` / `true` | 180000/1864 | 178136/0 | Rò toàn bảng (owner) / Sửa đúng (người gọi) |
| `hàm SECURITY DEFINER` / `INVOKER` | 10/2 | 8/0 | Rò chéo top-k / Sửa đúng (`2` dòng do C1) |
| `role BYPASSRLS (etl_job)` | 180000 | 178136 | Cho ETL, cần kiểm soát & audit |

  *Sửa & CI 4 đường lách:* (1) **Pool:** `SET LOCAL ROLE analyst`+`set_config(...,true)` trong transaction, `DISCARD ALL`; *CI:* cùng `pg_backend_pid()`, request 2 bỏ `set_config` trả `0`. (2) **View:** `security_invoker=true`; *CI:* `pg_class` assert 0 view thiếu và `foreign=0`. (3) **`SECURITY DEFINER`:** đổi `INVOKER`; *CI:* `pg_proc` assert 0 hàm `prosecdef=true` ngoài allowlist mà `analyst` có `EXECUTE`. (4) **`BYPASSRLS`:** `analyst` dùng `NOBYPASSRLS`, tách `etl_job`; *CI:* `pg_roles` chỉ `postgres`/`etl_job` có `rolbypassrls`/`rolsuper`, `pg_class` bật `relrowsecurity`+`relforcerowsecurity`.
- **C5:** `QD_FULL_SCAN_KB=100` (`vlab/txstore.py:253,326`) ≈ 2 560 vector: B18 (`1 864`), B95 (`358`) chạy `payload-index exact` (`1,0`), B1 (`17 605`) chạy `filtered HNSW` (`0,9967`), khớp C2. Ép filter Qdrant qua **API Gateway cô lập mạng** đọc **JWT `branch_id`** chèn `must: branch_id` (fail-closed) + RBAC; giá: +1–3 ms, phụ thuộc proxy, tách 100 collection đội RAM/Zipf.

## Phần D: cuộc đua giờ cao điểm

Lượt tốt nhất (`results/leaderboard.csv` d2; `results/race-2A202603770-pg-halfvec-20261207-183009.json`; 1/3 lượt, `slo_met=True`, khớp `submission/race-config.json`): `team=2A202603770`, `engine=pg-halfvec`, `build=m=16,ef_construction=40`, `params=ef_search=30`, **`score/qps=2 590,2`**, `p99=12,04 ms`, `recall=0,9259`, `ghosts=0`, `errors=0`, `size=185,6 MB`, `mem=1 032,2 MB` · `insert_lag_p99_s=0,188 s` · `erasure_lag_p99_s=0,175 s` · `write_ratio=0,996` (`2995/3000`, `239/240`). Bảo trì sau xoá (`results/churn-*.json`): `VACUUM` dọn sạch (`dead_rows→0`) trên `pg-halfvec` mất `19,58–53,23 s` (restore `37,11–83,10 s`), còn các lượt nhanh (`0,43–0,62 s` `halfvec`; `0,17–0,18 s` `vchordrq`) đều sót `238–656` dòng chết (`stats_after_maintenance.dead_rows>0`; nghi do `xmin` horizon, chưa xác minh; chưa có lượt `vchordrq` dọn sạch để so).

Năm câu giải thích (dẫn số Phần A–C):
1. Theo A3 (`ramp.csv`), ở `conc=16` Postgres chạm đầu gối (`srvCPU=3,90/4`, `p99=12,52 ms`), nên chọn `ef_search<40` chừa CPU cho ghi `+50/s`, xoá `4 khách/s`, giữ `p99=12,04≤25 ms`.
2. Theo B1–B2 (`sweep.csv`), chọn `pg-halfvec` thay `pg-hnsw` vì **giảm 50% size** (`185,6` vs `371,1 MB`, nhẹ cache/WAL khi QPS vùng `ef=20–40` trong nhiễu B2), nhanh hơn `pg-vchordrq` 42,7% ở recall ~0,904 và tránh `errors=8` Qdrant trên Windows.
3. Theo B2 (`sweep.csv`, nhiễu 3,1%) và B3 (`fraud.csv`, dao động build HNSW; trên Cohere `ef=30`, `churn-pg-halfvec-20261207-182410.json` và `race` lệch `0,9278` vs `0,9259`), chọn `ef_search=30` thay vì sát `20` (`0,9044`) để dư +2,6 pp khi chạy lại.
4. Theo B1 (`sweep.csv`), build `pg-halfvec` `efc=64` (`69,1 s`) chậm 4,5× `pg-vchordrq` (`15,2 s`), báo rủi ro chèn HNSW dưới `+50/s`; dượt `churn --conc 16` (`results/churn-*.json`): `m=20,efc=48` trượt (`7,20–9,37 s`), `efc=64` (`1,608/1,440/0,248 s` ở `ef=26/28/30`) bị nhiễu bởi `ef_search` và thứ tự chạy (cùng `ef=30`, `efc=64` `0,248 s`, `efc=40` `0,180–0,188 s` đều xa 2 s); chọn `m=16,efc=40` vì `insert_lag_p99` ổn định `0,180–0,201 s` cả 3 lần gồm `race` (`0,188 s`).
5. Theo Phần C (`branch.csv`, `leak-20261207-174653.json`), giữ vector trong Postgres kế thừa trực tiếp RLS (`FORCE`, `SET LOCAL`) và ACID (`ghosts=0`), không thêm hệ thống thứ hai.

## Phần E: memo kiến trúc cho hội đồng rủi ro (tối đa 1 trang)

**Lựa chọn:** **pgvector (`pg-halfvec`) trong PostgreSQL sẵn có** (`btree+exact` chi nhánh nhỏ, tạm đặt ngưỡng thận trọng <~2 500 dòng — *chưa đo giao điểm Postgres*; `HNSW+iterative_scan` chi nhánh lớn; *cần đo thêm `RLS+exact` ~2K dòng & `RLS+relaxed_order`*).

1. **Số đo:** Đua `conc=16`, `+50/s`, xoá `4/s` (`results/race-2A202603770-pg-halfvec-20261207-183009.json`): **`2 590,2` QPS**, **`p99=12,04 ms`**, **`recall=0,9259`**, **`insert_lag_p99=0,188 s`**, `0 ghost/lỗi`, `185,6 MB`. PaySim (`fraud.csv`): exact vỡ p99 (`32,69 ms`, `catch=0,8915`); HNSW `m=16,ef=40` `0,8646–0,8880` (`4,19–8,51 ms`). Chi nhánh 1% (`branch.csv`, B18): `rls` sụt `fill=0,043`; không RLS, `iter-relaxed` `fill=1,0`, `recall=0,9263` (`14,89–19,54 ms`), `exact-btree` `1,0` (`7,12–10,03 ms`).
2. **Cô lập chi nhánh:** `FORCE RLS` fail-closed trên `app.branch_id`, `analyst` (`NOBYPASSRLS`), `SET LOCAL`; 8 phép thử (`leak-20261207-174653.json`) xác nhận 4 đường rò và cách sửa (`foreign=0`). *Rủi ro & chi phí chính:* `SET` session, view/hàm mới, `etl_job` (chặn CI C4). Theo `vlab/txstore.py:168-171`, mỗi truy vấn RLS chạy `BEGIN`, `SET LOCAL ROLE`, `set_config`, `SELECT`, `COMMIT` (**5 khứ hồi** vs 1 không RLS). Trên nhánh thiết kế `RLS+exact-btree` (B18 <2 500 dòng không qua `iter-strict`), chỉ B95 (`358` dòng) có số đo: `rls` `18,59/27,13 ms` (d20,41) và `rls-iter` trên `btree` `10,56/26,21 ms` (d42,21) — 1/2 lượt vượt 25 ms → rủi ro chính là khứ hồi RLS; cần pipeline giảm khứ hồi và đo `RLS+exact` (~2K) lẫn `RLS+relaxed_order`.
3. **Dữ liệu nhạy cảm & quyền xoá:** Theo **Luật 91/2025/QH15**, **NĐ 356/2025/NĐ-CP** (NĐ 13/2023 hết hiệu lực 01/01/2026), lịch sử giao dịch là dữ liệu nhạy cảm (NĐ 356 Đ4.1.k, Đ4.2); vector gắn `customer_id` qua lineage chưa khử nhận dạng (Luật 91 Đ2.1, Đ12.1). Khi khách yêu cầu xoá (Đ4.1.d, Đ14.1), `DELETE` theo `customer_id` đạt `erasure_lag_p99=0,175 s` (`0 ghost`) << 20 ngày (NĐ 356 Đ5.4) → nút thắt là quy trình xác minh/đồng bộ. Tuy nhiên `churn` (Phần D) cho thấy `VACUUM` dọn sạch `19,58–53,23 s` và có lượt sót `238–656` dòng chết (nghi do `xmin` horizon, chưa xác minh), tức dữ liệu xoá có thể còn trên đĩa sau `VACUUM`. Để xoá an toàn (Đ14.3; báo lộ 72h Đ23.1, NĐ 356 Đ8), phải chặn giao dịch dài, `autovacuum` chặt, mã hoá và xoay vòng backup. Với ngoại lệ lưu trữ/phòng chống tội phạm (Đ14.2, Đ19.1.b; thông báo Đ14.5; pháp chế đối chiếu luật chuyên ngành), **xoá vector khỏi bảng online**, cách ly hồ sơ gốc sang kho hạn chế truy cập.
4. **Vận hành TT 09/2020/TT-NHNN** *(xác minh sửa đổi sau 2020)*: Xếp **Cấp độ 3** vì luồng phê duyệt 24/7 không ngừng ngoài kế hoạch (Đ5.4.c) và hệ thống nhiều thành phần lấy cấp cao nhất (Đ5.7; Cấp 4 nếu ≥10M khách, Đ5.5.b). Xếp vector là **Thông tin cá nhân** (Đ4.3), kiến nghị quy định nội bộ xếp **Thông tin bí mật** (Đ4.4: hạn chế tiếp cận vì gắn `customer_id`, nhãn gian lận) → mã hoá khi lưu (Đ8.3) + DLP (Đ8.4). Kế thừa Postgres: sao lưu 24h/DR ≤4h (Đ22, Đ49–52), log 3 tháng/1 năm không tự xoá (Đ26), tài khoản dịch vụ gắn chủ sở hữu & quyền tối thiểu `etl_job`/`analyst` (Đ28, Đ30), kiểm thử an toàn (Đ37, Đ42). Thêm Qdrant phải thẩm định lại Cấp 3/4, dựng proxy ép filter, nhân đôi sao lưu/kiểm toán.
5. **Rollback (Đ41):** Mục tiêu *(chưa đo)*: kill-switch ngắt tra vector **<1 phút**; dựng index song song giữ bản cũ hết canary để quay lại **<5 phút** *(build `pg-halfvec` `55,5 s`, `state.json`)*.
6. **Giới hạn bằng chứng:** PaySim mô phỏng; Cohere 100K là văn bản 768d nằm gọn RAM (~1 GB, khác trăm triệu giao dịch tràn đĩa); tải **closed-loop** (đánh giá thấp p99) trên Windows (Docker/WSL2 ghim vCPU trên CPU hybrid P/E i5-12450H, bão hoà `3,98/4` lõi); giao điểm Postgres, `RLS+exact` ~2K dòng, `RLS+relaxed_order` và rollback chưa đo.

## Ghi chú dùng AI

**Claude Code:** đọc repo, hướng dẫn CP0–CP4, kiểm tra chéo `results/`–`REPORT.md`, rà soát độ dài/lập luận. **Antigravity:** chạy lệnh, gỡ lỗi Windows (`PGHOSTADDR`, `errors=8/16`), tổng hợp bảng, xuất kiểm PDF A4 và rút gọn `REPORT.md`. **Học viên tự kiểm & quyết định:** mọi tệp `results/` do `lab.py` sinh nguyên bản (14 tệp frozen nguyên vẹn); tự đối chiếu số liệu, chọn cấu hình đua từ `churn --conc 16`, kiến trúc `pgvector`, phân loại Cấp 3/Thông tin bí mật (TT 09/2020) và cách ly ngoại lệ lưu trữ (Luật 91/2025, NĐ 356/2025), xác nhận bằng `python -m labkit`.
