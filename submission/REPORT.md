# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: D4C (1 thành viên: 2A202603644) · Máy: laptop Intel Core i7-1355U (10 nhân: 2 P + 8 E, 12 luồng), 16 GB RAM, Windows 11, chỉ có GPU tích hợp Iris Xe nên chạy **CPU-only** · Engine + phiên bản: llama.cpp b12977 (bản build sẵn `win-cpu-x64`, llama-server tự chọn `n_threads = 10`)
Model: **Qwen3-0.6B** (BF16 tải từ Hugging Face, tự `llama-quantize` ra Q8_0 và Q4_K_M). Đề dùng Qwen3-8B, nhưng trên CPU này một prompt 3k token không cache của 8B mất cỡ 2 phút, và chúng tôi không có file base logits 8B của GV; với 0.6B chúng tôi tự tính được base logits từ BF16 · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng llama-server (llama.cpp b12977, CPU) với **Qwen3-0.6B-Q8_0**, `-np 4`, prompt đặt khối system + tool cố định ở đầu, giờ và câu hỏi ở cuối. Q8_0 **qua gate** (mean KLD 0,0013, trùng top-1 97,6 %, 22/30 câu tiếng Việt, bằng BF16) và decode 38,6 t/s, gần gấp đôi BF16; Q4_K_M nhanh hơn (55,8 t/s) nhưng **trượt** cả cửa 1 lẫn cửa 3 nên không dùng. Ở SLO TTFT p95 ≤ 2 s, knee của `-np 4` là **0.165** req/s (`-np 1` và `-np 2` không có knee trong dải đo), nhưng ở mức đó ITL p50 đã chạm 100 ms và goodput chỉ 0.086 req/s. Nói thẳng: laptop CPU này chỉ phục vụ được vài tài xế cùng lúc. Muốn phục vụ cả đội xe cần GPU hoặc máy chủ.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0 (qua gate) | `results/quant.json` |
| Số slot (-np) | 4 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 0.165 (theo TTFT p95; ITL p50 lúc đó 100 ms, goodput 0.086) | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức (`servekit/kv.py`): bytes/token = 2 (K và V) × layers × kv_heads × head_dim × byte mỗi phần tử. Với KV f16 (2 byte):

| Config | layers | kv_heads | head_dim | B/token | MiB ở `-c 4096` |
|---|---|---|---|---|---|
| Qwen3-0.6B / 1.7B | 28 | 8 | 128 | 114.688 | 448,0 |
| Qwen3-4B / 8B | 36 | 8 | 128 | 147.456 | 576,0 |
| Qwen3-14B | 40 | 8 | 128 | 163.840 | 640,0 |

Đối chiếu với llama-server (`-v`, `-c 4096`, Qwen3-0.6B-Q4_K_M): KV f16 tính 448,00 MiB, server báo 448,0 MiB; KV q8_0 (34/32 byte mỗi phần tử) tính 238,00 MiB, server báo 238,0 MiB. **Lệch 0,00 %** ở cả hai. Lý do khớp tuyệt đối: Qwen3 là attention chuẩn (GQA 8 KV head), không có sliding window hay layer tuyến tính, và llama-server cấp đúng `-c` ô cho một chuỗi. Bản quant của trọng số (Q4_K_M) không ảnh hưởng KV: KV chỉ phụ thuộc kiểu cache `-ctk/-ctv`.

## 2 · Thứ tự prompt

**Dự đoán (ghi lúc 08/12/2026, trước khi chạy `2_prompt_order.py`):** A: từ lượt 2 trở đi gần như cả khối system + tool (~3k token) lấy từ cache, chỉ tính lại vài chục token giờ + câu hỏi, TTFT dưới 0,3 s. B (reuse 0): token giờ đổi ngay đầu prompt nên cache_n ≈ 0, mỗi lượt prefill lại toàn bộ ~3k token, TTFT cỡ vài giây trên CPU này (gấp ≥ 10 lần A). B (reuse 256): chúng tôi đoán reuse lấy lại được phần lớn khối sau token giờ, kéo B về gần A.

**Kết quả** (Qwen3-0.6B-Q4_K_M, 20 lượt, `-np 1`, `--n-predict 8`; trung vị theo lượt):

| Biến thể | TTFT trung vị | prompt_n (tính lại) | cache_n (lấy từ cache) |
|---|---|---|---|
| A · reuse 0 | **1088 ms** | 42 | 2.990 |
| B · reuse 0 | **17173 ms** | 3.018 | 14 |
| B · reuse 256 | **17084 ms** | 3.018 | 14 |

B chậm hơn A khoảng **16 lần**, và `cache_n` cho thấy lý do: ở B chỉ 14 token đầu (phần template trước token giờ) được dùng lại, ~3.018 token còn lại phải prefill lại mỗi lượt (~176 token/s trên CPU này). Nửa đầu dự đoán đúng. **Nửa sau sai:** `--cache-reuse 256` không cứu được B (cache_n vẫn 14). Trong b12977 vòng reuse chỉ bỏ qua token *thừa trong cache* để tìm đoạn khớp, không bỏ qua token *mới* của prompt, nên một token giờ đã đổi ở đầu chặn mọi khớp phía sau.

Thí nghiệm `--trim-demo` (prompt mới = prompt cũ bỏ đi ghi chú ở đầu, tức cắt lịch sử): reuse 0 vẫn prefill lại 3.000 token (16.233 ms), reuse 256 lấy lại 3.002 token từ cache và chỉ tính 1 token (**183 ms**). Đó mới là việc `--cache-reuse` làm được.

A vẫn mất ~1,1 s dù chỉ tính 42 token: trên CPU, 42 token mới phải attend qua ~3k token đã cache, tốn ~28 ms/token (xem log sweep). Kết luận cho Trợ lý Vận hành: **đặt khối system + 18 tool cố định ở đầu, giờ và câu hỏi ở cuối**.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (ghi trong `submission/gate.json` trước khi chạy `3_quant.py`): mean KLD ≤ 0,05; trùng token đầu ≥ 90 %; tụt điểm tiếng Việt ≤ 7 điểm % so với bản lớn nhất (BF16). Lý do: trợ lý giải mã greedy nên token đầu là thứ thật sự in ra cho tài xế; 30 câu thì ±1 câu là nhiễu, nên cho tụt tối đa 2 câu.

Base logits tự tính từ Qwen3-0.6B-BF16 (`data/logix/kld_text.txt`, 8 chunk × 512 token, cùng `-c` và số chunk cho mọi bản). Tốc độ: `llama-bench` pp512 / tg128, lặp 5 lần, mean ± stddev.

| Bản | GiB | tg128 t/s | pp512 t/s | mean KLD | top-1 % | PPL(Q)/PPL(base) | VN /30 | Gate |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | 0.37 | 55.8 ± 1.2 | 310 ± 7 | 0.0592 | 85.4 | 1.046 | 17 | **trượt** cửa 1 và cửa 3 |
| Qwen3-0.6B-Q8_0 | 0.60 | 38.6 ± 0.4 | 192 ± 3 | 0.0013 | 97.6 | 1.001 | 22 | **qua** |
| Qwen3-0.6B-BF16 | 1.12 | 20.0 ± 0.4 | 212 ± 1 | 0 | 100.0 | 1.000 | 22 | qua (tham chiếu) |

Cửa 2 (context dài) không chạy: tuỳ chọn trong lab, phải làm trước khi ship thật.

**Quant tăng tốc decode rõ rệt**: 20,0 → 38,6 → 55,8 t/s (decode bị giới hạn bởi băng thông bộ nhớ, trọng số nhỏ hơn thì đọc nhanh hơn). **Prefill thì không theo quy luật đó**: Q8_0 (192 t/s) còn chậm hơn BF16 (212 t/s), nhưng Q4_K_M lại nhanh hơn BF16 46 % (310 t/s). Khác với số của GV trên Apple M4 (prefill gần như ngang nhau): trên CPU x86 không có GPU, prefill bị giới hạn bởi tính toán và tốc độ phụ thuộc kernel nhân ma trận của từng kiểu quant, nên "quant không tăng tốc prefill" chỉ đúng một nửa ở máy này. Q4_K_M nhanh nhất nhưng tụt 5 câu tiếng Việt (16,7 điểm %) và chỉ trùng 85,4 % token đầu, nên **không ship Q4_K_M**; Q8_0 giữ nguyên điểm BF16 với tốc độ decode gần gấp đôi.

![Quant ladder](../results/quant.svg)

## 4 · Knee

**SLO (ghi lúc 08/12/2026, trước khi chạy `4_sweep.py`):** TTFT p95 ≤ 2 s, ITL trung bình mỗi request ≤ 100 ms. Dự đoán: trên CPU 10 nhân, `-np 2` cho knee cao nhất; `-np 4` làm ITL tăng mà không thêm request xong mỗi giây.

**Cách đo:** Qwen3-0.6B-Q8_0 (bản qua gate), tải open-loop Poisson (seed 22, cùng một chuỗi đến cho mọi mức), prefix dùng chung ~3k token (bố cục A), `--n-predict 32` + `ignore_eos`, `-c = 4096 × -np`, warm-up mọi slot trước khi đo. Một request chạy riêng: TTFT ~1,3 s, cả request ~3 s, cache_n 2.986. Prefill 42 token mới mất ~1,2 s vì phải attend qua 3k token đã cache, và decode ở context 3k chỉ ~18 t/s (so với 38,6 t/s của tg128 ở context ngắn).

**Lần 1** (`results/sweep-highrate.json`, n = 20, rate tự chọn 0,165–0,988 req/s): **không có knee** ở cả `-np 1/2/4`. Ngay mức thấp nhất 0,165 req/s, p95 TTFT đã là 5,70 s / 5,29 s / 3,72 s. Vì vậy chúng tôi giữ nguyên SLO và đo thêm ở rate thấp.

**Lần 2** (`results/sweep.json`, n = 15, rate 0,03 / 0,06 / 0,1 / 0,165 req/s). Ở lần 2, `-np 1` tự dừng sau 2 mức (p95 3,96 s và 5,10 s, vượt 2,5 × SLO), nên chúng tôi đo lại riêng `-np 1` đủ 4 mức với cùng rate, seed, n và SLO (`--stop-factor 1000`). Đường `-np 1` trong `results/sweep.json` là lần đo lại đó (bản gốc: `results/sweep-np1-rerun.json`); `-np 2/4` lấy từ `results/sweep-run2.json`. Trường `merged_from` trong file ghi rõ nguồn.

| -np | rate (req/s) | p95 TTFT (s) | ITL p50 (ms) | ITL p95 (ms) | goodput (req/s) | % request đạt cả hai SLO |
|---|---|---|---|---|---|---|
| 1 | 0.03 | 2.91 | 46 | 49 | 0.028 | 93 |
| 1 | 0.06 | 3.78 | 46 | 52 | 0.052 | 87 |
| 1 | 0.1 | 4.48 | 46 | 49 | 0.072 | 73 |
| 1 | 0.165 | 5.12 | 46 | 51 | 0.086 | 53 |
| 2 | 0.03 | 2.09 | 49 | 141 | 0.026 | 87 |
| 2 | 0.1 | 2.19 | 58 | 123 | 0.085 | 87 |
| 2 | 0.165 | 3.22 | 80 | 116 | 0.107 | 67 |
| 4 | 0.03 | 1.64 | 49 | 118 | 0.028 | 93 |
| 4 | 0.1 | 1.40 | 59 | 199 | 0.059 | 60 |
| 4 | 0.165 | 1.39 | 100 | 154 | 0.086 | 53 |

Knee (rate cao nhất có p95 TTFT ≤ 2 s và hàng chờ không dài ra): **`-np 1`: không có** (kể cả ở 0,03 req/s, chỉ cần hai request chồng nhau là request sau phải chờ trọn ~3 s); **`-np 2`: không có** (p95 2,09 s, trượt SLO 0,09 s); **`-np 4`: 0.165 req/s** (≈ 10 request/phút). Dự đoán `-np 2` thắng là sai: trên máy này, thêm slot giúp TTFT vì request mới không phải xếp hàng sau request đang decode, nó được prefill ngay trong cùng batch.

**Giá của việc thêm slot là ITL:** `-np 1` giữ ITL p95 ≤ 52 ms ở mọi rate nhưng TTFT tăng đều theo hàng chờ. Ở 0,165 req/s, ITL p50 tăng từ 46 ms (`-np 1`) lên 100 ms ở `-np 4`, đúng bằng ngưỡng, và ITL p95 là 154 ms. Tính cả hai SLO trên từng request, chỉ 53 % request đạt; goodput 0.086 req/s, thấp hơn `-np 2` (0.107 req/s, nhưng `-np 2` trượt TTFT). Knee 0.165 là knee theo TTFT; nếu đòi cả ITL thì điểm vận hành an toàn của `-np 4` là cỡ 0,03 req/s (93 % request đạt).

**Tái lập kém:** cùng `-np 4`, cùng 0,165 req/s, lần 1 đo p95 3,72 s, lần 2 đo 1,39 s; cùng `-np 1`, 0,03 req/s, lần 2 đo 3,96 s, lần đo lại 2,91 s. Với n = 15 thì p95 chính là request chậm nhất, n = 20 thì là request chậm thứ hai, nên chỉ một lần hai request chồng nhau là đủ đổi kết luận. Knee 0.165 của `-np 4` cần đo lại với n lớn hơn trước khi tin.

![Knee](../results/sweep.svg)

## Giới hạn

- **Model nhỏ hơn đề.** Qwen3-0.6B thay cho Qwen3-8B. Trên CPU này 8B chậm hơn nhiều, nên knee của 8B sẽ thấp hơn hẳn; số ở đây không dùng thay cho 8B được. Kết luận định tính (bố cục prompt, reuse, gate loại Q4_K_M) có thể khác ở 8B: model lớn thường chịu quant tốt hơn.
- **Laptop CPU, Windows, đo nối tiếp trong một buổi tối.** Không khoá tần số CPU và không tắt app nền. CPU dòng U hạ xung khi rảnh và khi nóng: một nguyên nhân có thể khiến TTFT lúc tải nhẹ (~1,3 s) cao hơn lúc tải đều. llama-server tự chọn 10 luồng, gồm cả 8 nhân E; không thử `-t` khác.
- **Sweep ít mẫu.** 15 request mỗi mức, nên p95 là request chậm nhất. Hai lần đo cùng điểm (`-np 4`, 0,165 req/s) cho 3,72 s và 1,39 s. Knee của `-np 4` chưa đáng tin trước khi chạy lại với n ≥ 50.
- **Knee chỉ tính theo TTFT.** ITL được báo riêng. Tính cả hai SLO thì không cấu hình nào giữ ≥ 95 % request đạt ở các rate đã đo.
- **Gate:** KLD trên 8 chunk × 512 token của một văn bản synthetic; 30 câu tiếng Việt, nên ±1 câu là nhiễu. Cửa 2 (context dài) không chạy.
- **Tốc độ llama-bench:** 5 lần lặp, có stddev; pp512/tg128 đo ở context ngắn nên lạc quan hơn tốc độ thật với prompt 3k token (decode ở 3k chỉ ~18 t/s).
- **Sửa starter cho Windows:** `servekit/server.py` dùng `terminate()` thay `SIGINT` khi dừng server (Python trên Windows không gửi được SIGINT); chạy mọi script với `PYTHONUTF8=1`. Không đổi gì trong cách đo.
