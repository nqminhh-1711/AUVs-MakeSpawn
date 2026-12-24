THU MUC SAU KHI DON DEP
- code/: thuat toan, routing, du lieu, huan luyen va module ban kinh truyen thong.
- scripts/: run_*.py, tao bieu do, tao PDF va chay ablation mmGA.
- tests/: kiem thu; docs/: huong dan, bao cao thiet ke va ban do chuyen file.
- archive/experiment_snapshots/: ban code lich su nguyen trang, khong phai code hien hanh.
- ../result/: du lieu ket qua; nhan_xet/: PDF nhan xet; reports/: bao cao tong hop;
  mmga_ablation_40n_10a/: du lieu, bieu do va PDF ablation hien tai.

Ban kinh truyen thong: xem docs/RADIUS_USAGE.txt.
Ablation mmGA: xem docs/MMGA_ABLATION.md.

CAU TRUC DU AN
- code/: module thuat toan, du lieu, huan luyen va bo giai tuyen.
- scripts/: cac file run_*.py de chay thi nghiem.
- docs/: huong dan ky thuat va bao cao thiet ke (.docm).
- ../result/: ket qua, anh va bieu do; PDF nhan xet o ../result/nhan_xet/.
- tests/: kiem thu; third_party/: bo giai LKH; .venv/: moi truong Python.

Chay tu thu muc goc du an:
    .\.venv\Scripts\python.exe scripts/run_default.py
Hoac mo script trong scripts/ va bam Run Python File trong VS Code.
Kiem thu trong PowerShell:
    $env:PYTHONPATH = "code"
    .\.venv\Scripts\python.exe -m unittest discover -s tests -v

CH?Y TRONG VS CODE
M? run_default.py, ch?nh N_AUVS, N_SENSORS, SEEDS ? ??u file r?i b?m Run Python File.
Ch?n Python interpreter: .venv/Scripts/python.exe c?a d? ?n.
N_SCENARIOS l? s? m?i tr??ng; m?i m?i tr??ng ch?y v?i m?i seed trong SEEDS.
K?t qu? ???c l?u t?i result/ ? th? m?c cha, m?i l?n Run t?o m?t th? m?c m?i.
C?c file thu?t to?n v? x? l? d? li?u c?n l?i l? module c?n thi?t cho file ch?y t?ng.
Lu?ng terminal/Anaconda v? c?c l?nh c? ???c gi? trong docs/how_to_run_code.txt.

Multi-AUV task allocation: minimum closed-depot makespan

Mục tiêu: min max_k T_k, trong đó tuyến của mỗi AUV xuất phát và quay về
depot chung tại ô (0, 0, 0). Tất cả AUV xuất phát cùng thời điểm 0.
Chi phí chỉ là thời gian di chuyển từ ma trận A*. Chưa cộng thời gian phục vụ.
Không còn mô hình năng lượng trong các thuật toán hoặc dữ liệu sinh mới.

Hai mô hình DRL:
- auv_ga_ndqn.py: GA + N-step DQN.
- auv_qrdqn_ga.py: GA + N-step QRDQN.

GA độc lập theo slide được triển khai trong auv_ga.py và được thêm vào
run_default.py để so sánh cùng NDQN/QRDQN. Xem docs/GA_IMPLEMENTATION.md về cấu hình
100 cá thể × 150 thế hệ, các toán tử và lựa chọn bộ giải tuyến LKH/shared.

File chạy theo bảng tham số mặc định:
    python scripts/run_default.py
    python scripts/run_default.py --n-auvs 2 --grid-size 300
    python scripts/run_default.py --seeds 7 13 2026 --repeats 3
Mặc định chạy cả ga, ndqn, qrdqn. Chọn riêng bằng --models ga hoặc chọn
một nhóm bằng --models ga ndqn. Cùng scenario/seed dùng cùng ma trận và
bộ đánh giá tuyến; lưu seed_schedule.json và ngân sách từng thuật toán.
Mặc định 20 cảm biến, 4 AUV, ô 100 m, tốc độ 1 m/s, hải lưu 0,8 m/s,
bán kính 100 m và 30 lần chạy lấy trung bình. Chọn 2–5 AUV, ô 100–300 m.
Cả hai bộ sinh dữ liệu hiện dùng không gian cố định 1000³ m³. Ô biên được
cắt ngắn khi kích thước ô không chia hết 1000 m; file dữ liệu cũ không bị sửa.

Cài đặt và chạy từ thư mục dự án:
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    $env:PYTHONPATH = "code"
    python -m unittest discover -s tests -v

Hỗ trợ CPU hoặc GPU qua --device cpu / cuda / auto. Cần LKH native cho bộ đánh giá tuyến. Môi trường Windows hiện có bản elkai/LKH đã biên dịch tại third_party; xem docs/LKH_IMPLEMENTATION.md để cài/biên dịch và kiểm chứng audit.
Stable-Baselines3 và sb3-contrib được ghim cùng phiên bản để dùng N-step native.
HPO mặc định tắt cho cả hai mô hình; bật rõ bằng --hpo khi cần.

Ma trận có N+1 hàng/cột: depot ở chỉ số 0, N cảm biến ở chỉ số 1..N.
Dataset cũ chỉ có cảm biến được bổ sung các cạnh depot bằng A* khi đọc,
không sửa file gốc. Nên sinh dataset mới để mọi cạnh dùng heuristic A* đã sửa.
Checkpoint năng lượng cũ không tương thích; cần huấn luyện lại.

Luồng mã chính:
- lkh_routing.py: LKH native có hướng, tuyến về depot, seed ổn định và audit.
- routing_makespan.py: tuyến khép kín, makespan, GA, cache và adapter depot.
- makespan_rl.py: môi trường, reward, NDQN/QRDQN, HPO và lưu nghiệm tốt.
- dataset_makespan.py: sinh/lưu/đọc dataset chung.
- train_model.py: huấn luyện trên một hoặc nhiều cấu hình dataset.
- run_experiment.py: so sánh hai mô hình, CSV và biểu đồ makespan.

Mỗi lượt chạy lưu best_solution.json độc lập với best_model.zip.
GA độc lập lưu ga_solution.json. Các biểu đồ hội tụ và so sánh nằm trong plots/:
convergence.png, convergence_progress.png, comparison.png; có CSV nguồn.
CSV ghi riêng makespan_s (nghiệm tốt nhất), policy_makespan_s (policy tham lam)
và ga_makespan_s (baseline), tránh nhầm nghiệm GA giữ lại với kết quả policy.

Xem docs/how_to_run_code.txt và BAO_CAO_CHUYEN_DOI_MAKESPAN.md để biết thêm.
Hướng dẫn so sánh ba thuật toán: docs/COMPARISON_GUIDE.md.
