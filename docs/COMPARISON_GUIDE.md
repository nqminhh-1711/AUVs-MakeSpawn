# So sánh GA, NDQN và QRDQN trong run_default.py

`run_default.py` mặc định chạy **cả ba thuật toán**: `ga`, `ndqn`, `qrdqn`.
GA độc lập gọi phần khởi tạo trong `first-routing.py` như trước; không thay GA nhỏ dùng để khởi tạo hai mô hình DRL.

## Seed và dữ liệu dùng chung

```powershell
python scripts/run_default.py --seed 42
python scripts/run_default.py --seed 42 --seeds 7 13 2026 --repeats 3
python scripts/run_default.py --models ga ndqn --seeds 7 13 --repeats 3
```

- `--seed`: seed gốc sinh dữ liệu; scenario i có seed `--seed + i`.
- Không truyền `--seeds`: mỗi scenario dùng một optimizer seed `--seed + scenario_id`, giống nhau cho ba thuật toán.
- Truyền `--seeds`: mỗi scenario được chạy với từng seed trong danh sách; seed trùng được gộp. `--repeats 3 --seeds 7 13 2026` tạo 9 lượt mỗi thuật toán, tổng 27 lượt nếu chọn cả ba.
- Seed là số nguyên không âm nhỏ hơn `2**32`.
- Các thuật toán của cùng scenario/seed dùng chính xác cùng delay matrix. Kết quả ghi hash SHA-256, seed sinh scenario và seed tối ưu riêng.
- Manifest `training/seed_schedule.json` ghi lịch chạy. Mỗi tổ hợp có thư mục riêng: `training/dataset/scenario_XXXX/seed_Y/{ga,ndqn,qrdqn}/`.

Không thay đổi các mặc định vật lý: 20 cảm biến, 4 AUV, ô 100 m, miền 1000³ m³, tốc độ AUV 1 m/s, tham số hải lưu 0,8 m/s và 30 scenario. Có thể đổi số AUV 2–5, ô 100–300 m như trước.

## Cùng mục tiêu và bộ đánh giá tuyến

Tất cả tối thiểu hóa makespan tuyến khép kín về depot 0, không tính năng lượng. Runner hiện bắt buộc **LKH native** cho cả GA, GA-NDQN và GA-QRDQN, với `--lkh-runs 2`. Reward sau mỗi phân công được tính từ tuyến LKH của từng AUV; GA nhỏ và đánh giá cuối dùng cùng bộ giải. Tuyến rỗng hoặc một sensor được tính trực tiếp vì chỉ có một tuyến khả dĩ.

Seed LKH phụ thuộc ma trận và tập sensor; cache chỉ tái sử dụng nghiệm LKH, không thay bằng bộ giải khác. Mỗi lượt có `routing_audit.json` để kiểm chứng số lần gọi native và hash binary. Xem [LKH_IMPLEMENTATION.md](LKH_IMPLEMENTATION.md) để cài/biên dịch và chạy lại các bộ dữ liệu.

Ngân sách được ghi rõ trong `training/run_config.json` và CSV:

| Thuật toán | GA population | GA generations | Học DRL |
|---|---:|---:|---:|
| GA độc lập | 100 | 150 | Không |
| GA-NDQN | 20 | 30 | 10.000 timestep |
| GA-QRDQN | 20 | 30 | 10.000 timestep |

HPO tắt trong runner so sánh. Có thể đổi `--ga-pop`, `--ga-generations`, `--drl-ga-pop`, `--drl-ga-generations`, `--timesteps`. Các ngân sách này **không tương đương về lượng tính toán**. Runtime gồm khởi tạo, tối ưu, đánh giá cuối và lưu artifact, không gồm sinh A* hoặc vẽ biểu đồ; có thể chịu ảnh hưởng warm-up thư viện/phần cứng.

## Dữ liệu hội tụ và biểu đồ

Mỗi lượt chạy xuất `convergence.csv`, gồm:

- `iteration`, `unit`: thế hệ GA hoặc timestep DRL.
- `progress`: tỷ lệ ngân sách đã dùng, từ 0 tới 1.
- `elapsed_seconds`: thời gian từ đầu phần tối ưu, gồm chuẩn bị/khởi tạo của thuật toán.
- `makespan_s`: giá trị đánh giá hiện tại; ở DRL có thể là phương án đang được hoàn thiện bằng hậu tố GA, chưa phải kết quả cuối episode.
- `best_makespan_s`: makespan tốt nhất đã tìm được, bao gồm nghiệm được giữ lại.
- `phase`: khởi tạo, bước học/kết thúc episode, thế hệ GA hoặc đánh giá cuối.

Biểu đồ **best-so-far** được tạo tự động trong `plots/`:

1. `convergence.png`: ba đường GA, GA-NDQN và GA-QRDQN trên cùng một biểu đồ; trục x là phần trăm ngân sách riêng, trục y là best-so-far makespan (giây), vùng tô thể hiện ± độ lệch chuẩn.
2. `convergence_progress.png`: cùng biểu đồ trên, giữ tên file để tương thích. Phần trăm ngân sách không có nghĩa là số lượt đánh giá hay thời gian tính bằng nhau. Số thế hệ GA và timestep DRL vẫn được lưu trong CSV. Cách vẽ này áp dụng cho các lần xuất tiếp theo; các ảnh đã có không được cập nhật tự động.
3. `comparison.png`: makespan cuối tốt nhất và runtime của các thuật toán.

Dữ liệu raw ở `convergence_raw.csv`; dữ liệu tổng hợp ở `convergence_summary.csv`. Biểu đồ hội tụ được lấy mẫu tại 101 mốc tiến độ bằng giữ giá trị gần nhất đã quan sát, không nội suy tuyến tính để tạo cải thiện giả. Bản raw giữ các mốc gốc.

Đường là mean, vùng là ± độ lệch chuẩn tổng thể (`ddof=0`), không phải khoảng tin cậy. Chỉ các cặp `(config, scenario_id, seed)` mà tất cả thuật toán được chọn đều thành công mới tham gia biểu đồ so sánh. `plot_metadata.json` ghi số cặp và số scenario. Nếu không có cặp chung thành công, chương trình ghi thông báo và bỏ qua biểu đồ thay vì điền số 0.

`summary.csv`/`summary.json` ở thư mục gốc vẫn ghi thống kê từng thuật toán trên những lượt thành công của thuật toán đó, kèm số lượt lỗi và số quan sát cho mỗi metric. Vì vậy khi có lỗi, thống kê tổng thể này có thể dùng tập mẫu khác biểu đồ paired; không che giấu lỗi hoặc coi các tập mẫu đó tương đương.

## Loss của NDQN và QRDQN

NDQN dùng MSE trong `dqn_mse.py`, lấy trung bình bình phương sai số TD trên batch.
QRDQN dùng Quantile Huber loss chuẩn của `sb3_contrib.QRDQN`: so sánh mọi cặp
quantile hiện tại và target, với trọng số bất đối xứng theo mức quantile.
Cả hai giữ N-step return, gamma=1 và cùng reward makespan.
`training_config.json` ghi `loss=mse` cho NDQN, `loss=quantile_huber` cho QRDQN.
Cần huấn luyện lại QRDQN để đánh giá với loss chuẩn; trọng số học bằng MSE
trước đây không tự trở thành các quantile đã hiệu chỉnh khi nạp lại.

## Phân biệt GA, nghiệm giữ lại và policy

CSV ghi riêng `makespan_s`, `policy_makespan_s` và `ga_makespan_s`. Với DRL, đường best-so-far có thể giữ một nghiệm từ GA hoặc một phương án gặp khi khám phá; không được diễn giải như chất lượng policy ở mọi timestep.

GA độc lập không có policy, nên `policy_makespan_s` và `ga_makespan_s` để trống thay vì gán số giả. Baseline của quần thể GA độc lập ghi riêng ở `initial_makespan_s`.

Ngẫu nhiên của thuật toán được gán seed qua GA và SB3; không khẳng định tái lập bit-for-bit giữa các GPU, hệ điều hành hoặc phiên bản thư viện khác nhau. Khi đánh giá nhiều optimizer seed trên cùng scenario, các lượt đó chia sẻ cùng môi trường; vùng std trên biểu đồ không phải chứng cứ độc lập thống kê hay kiểm định hơn kém.

## Tổng hợp lại kết quả đã lưu

Nếu thí nghiệm dừng trước khi chạy hết, có thể tạo bảng tổng hợp và biểu đồ từ các scenario đã hoàn tất, không cần học lại. Chạy từ thư mục dự án:

```powershell
.\.venv\Scripts\python.exe summarize_saved_run.py ..\result\LKH_experiments\20nodes_4auvs_10000steps --first-scenarios 5
```

Lệnh yêu cầu đủ kết quả của mọi thuật toán và optimizer seed trong 5 scenario đầu; nếu thiếu sẽ báo lỗi. Lệnh ghi `summary.csv`, `summary.json`, thư mục `plots` và `saved_run_summary.json` ghi phạm vi tổng hợp thực tế. CSV kết quả gốc và cấu hình thí nghiệm ban đầu được giữ nguyên. Công cụ này chỉ tổng hợp dữ liệu, không tự dừng tiến trình đang chạy. Có thể dùng `--destination` để ghi bảng/biểu đồ vào một thư mục khác.

## Chạy biến thể số cảm biến, số AUV và số scenario

Không cần Anaconda. Mở Terminal PowerShell tại thư mục dự án và dùng môi trường `.venv` hiện có:

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -u run_variation.py --n-nodes 30 --n-auvs 5 --scenarios 5
```

`run_variation.py` mặc định 30 cảm biến, 5 AUV và 5 scenario; cảm biến không tính depot (ma trận 31 × 31). Ba tham số số lượng nhận số nguyên dương; số cảm biến không được vượt số ô khả dụng sau khi dành một ô cho depot (999 với lưới mặc định). `--repeats` là tên thay thế của `--scenarios`. File này không áp dụng giới hạn 20 cảm biến của CLI `run_default.py`.

Các tham số còn lại được lấy trực tiếp từ cấu hình mặc định của `run_default.py`: miền 1000 m mỗi chiều, ô 100 m, vận tốc AUV 1 m/s, `current_max=0.8`, bán kính 100 m, depot ô (0,0,0), seed cơ sở 42, GA độc lập 100 cá thể/150 thế hệ, GA nhỏ 20 cá thể/30 thế hệ, mỗi DQN 10.000 bước, backend LKH native và 2 runs cho mỗi tuyến cache miss. Thiết bị giữ `auto`. GA khởi tạo cho DQN vẫn là GA nhỏ hiện hành, chưa chuyển sang `first-routing.py`.

Luôn chạy cả GA, GA-NDQN và GA-QRDQN; 5 scenario tương ứng 15 lượt tối ưu. Các thuật toán cùng scenario dùng cùng ma trận và seed `42 + scenario_id`. Mỗi mô hình DRL vẫn học riêng trên từng scenario.

Kết quả mặc định nằm tại `../result/variation_30nodes_5auvs_5scenarios/`, gồm `summary.csv`, `summary.json`, `training/makespan_results.csv`, các mô hình/nghiệm từng lượt và thư mục `plots` với `comparison.png`, `convergence.png`, `convergence_progress.png` cùng dữ liệu hội tụ CSV. Biểu đồ được tạo khi hoàn tất toàn bộ lượt chạy. `default_experiment_config.json` giữ tên theo pipeline dùng chung; trường `parameters` ghi số lượng thực tế của biến thể, còn `defaults` mô tả mặc định gốc.

Có thể đổi tên thư mục qua `--output`; nếu thư mục đã có dữ liệu thì lệnh yêu cầu chọn thư mục khác để giữ kết quả cũ. Ví dụ:

```powershell
.\.venv\Scripts\python.exe -u run_variation.py --n-nodes 40 --n-auvs 6 --scenarios 3 --output ..\result\variation_40nodes_6auvs_3scenarios
```

## Chạy kiểm tra nhanh

```powershell
python scripts/run_default.py --n-nodes 4 --n-auvs 2 --grid-size 300 --repeats 2 --seeds 7 13 --timesteps 48 --ga-pop 10 --ga-generations 7 --drl-ga-pop 4 --drl-ga-generations 1 --device cpu --output .test-artifacts/three_algorithm_comparison
```

Lệnh trên là ví dụ kiểm tra luồng chạy với 4 cảm biến và 2 AUV, không phải benchmark hoặc bằng chứng hội tụ. Các kết quả không dùng LKH trước đây được thay bằng bốn cấu hình LKH tại `../result/LKH_experiments/`: 20 cảm biến/4 AUV/5 scenario ở 10.000 và 20.000 bước, 30 cảm biến/5 AUV/1 scenario ở 10.000 bước, 40 cảm biến/5 AUV/5 scenario ở 10.000 bước. Xem `all_summaries.csv`, `all_runs.csv` và báo cáo Markdown/Word hiện hành.
## Ch?y t?ng trong VS Code

M? `run_default.py`, ch?nh `N_AUVS`, `N_SENSORS`, `SEEDS`, r?i b?m Run Python File.
`N_SCENARIOS` l? s? m?i tr??ng ??c l?p; `DATASET_SEED` l? seed sinh m?i tr??ng.
M?i m?i tr??ng ???c t?i ?u v?i t?ng seed trong `SEEDS` cho c? ba thu?t to?n.
K?t qu? m?i l?n b?m Run n?m trong th? m?c m?i c? th?i gian t?i `../result/`.

CLI v? lu?ng Anaconda trong `how_to_run_code.txt` v?n d?ng ???c.
