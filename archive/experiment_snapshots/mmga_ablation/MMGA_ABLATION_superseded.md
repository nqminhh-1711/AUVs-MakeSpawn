# Ablation study của mmGA

Chạy từ thư mục gốc dự án bằng môi trường `.venv` hiện có:

```powershell
.\.venv\Scripts\python.exe scripts/run_mmga_ablation.py --scenarios 5 --seeds 42 43 44 --workers 4
.\.venv\Scripts\python.exe scripts/create_mmga_ablation_report.py
```

Kết quả nằm ở `../result/mmga_ablation/`. PDF tổng hợp là
`ABLATION_STUDY_mmGA.pdf`; hình PNG/SVG nằm trong `plots/`.

## Thiết kế đã chạy

- Hai bộ ma trận đóng băng: `seed45_20nodes_4auvs_20scenarios/dataset` và
  `seed45_40nodes_5auvs_12scenarios/dataset`, lấy scenario 0 đến 4.
- Ba seed tối ưu: 42, 43, 44; mỗi cấu hình có 5 môi trường độc lập với nhau
  theo cách tạo bộ dữ liệu, và 3 lần lặp tối ưu trên mỗi môi trường.
- Quần thể 100, 150 vòng chọn cặp bố mẹ; LKH thường/elite đều 2 lần.
- Tám biến thể: full, no crossover, no mutation, no VND, no restart,
  no diversity rank, random parents, no crossover + no VND.
- Mục tiêu: makespan có hướng, ghé tâm sensor, quay về depot. Không dùng
  hậu xử lý bán kính truyền thông trong thí nghiệm này.

`code/mmga_ablation.py` dùng lớp con và giữ nguyên `MemeticGA` gốc. Bản full
được kiểm thử cho cùng lịch sử makespan và nghiệm như thuật toán gốc.

## Ý nghĩa chính xác của các loại bỏ

- **No crossover:** truyền hai bố mẹ nguyên trạng vào bước đột biến/VND/LKH.
  Giữ quy tắc gốc ép đột biến cá thể trùng quần thể. Vì thế bản này vẫn có
  khả năng sinh nghiệm mới; không phải thuật toán chỉ sao chép bố mẹ.
- **No mutation:** tắt cả nhánh xác suất lẫn nhánh đột biến bắt buộc.
- **No VND:** bypass toàn bộ VND, gồm cả lúc restart; tắt ngân sách VND
  thường/khởi tạo lại và ejection-chain. Không ablation từng lân cận.
  Ejection-chain mặc định vốn bằng 0 ở tất cả các bản.
- **No restart:** đặt ngưỡng đình trệ cao hơn toàn bộ ngân sách vòng lặp.
- **No diversity rank:** chỉ chọn survivor theo chất lượng, giữ dedup và elitism.
- **Random parents:** thay tournament size 5 bằng chọn hai cá thể ngẫu nhiên.
- **No crossover + no VND:** loại bỏ đồng thời hai khối để xem tương tác.

LKH vẫn giữ ở mọi bản; bỏ LKH sẽ đồng thời thay đổi chất lượng tuyến bên
trong các nhóm sensor và không còn là thí nghiệm loại bỏ riêng VND.

## Kiểm soát và giới hạn

Mọi nhóm so sánh có cùng SHA-256 ma trận, cùng danh sách phân công ban đầu
và makespan ban đầu. Runner kiểm tra điều này khi đủ lượt; report kiểm tra
lại và xác nhận số lời gọi toán tử đã tắt bằng 0. Lịch sử best-so-far phải
không tăng. Mỗi nghiệm phải chứa mọi sensor đúng một lần.

150 vòng chọn cặp không phải 150 thế hệ thay toàn bộ quần thể. Số con thực tế
và số lần đánh giá khác nhau giữa các bản. Cùng seed không giữ nguyên chuỗi
ngẫu nhiên sau khi bỏ một toán tử. Vì vậy có cả biểu đồ theo vòng lặp,
ngân sách thời gian chung, runtime toàn lượt và số lời gọi LKH.

Thời gian được đo trong 4 tiến trình đồng thời; không coi đây là benchmark
tốc độ CPU độc lập. Đồ thị thời gian chung bỏ thời gian khởi tạo, lấy ngân sách
nhỏ nhất trong 8 bản của cùng môi trường/seed, và dùng step-hold không nhìn
trước kết quả tương lai.

Các khoảng bootstrap 95% dùng 20.000 lần lấy mẫu lại trên **môi trường** sau
khi gộp seed. Không coi các seed trên cùng ma trận là môi trường độc lập.
Với 5 môi trường mỗi cấu hình, phân tích mang tính thăm dò; các khoảng chưa
điều chỉnh so sánh nhiều giả thuyết. Đóng góp được hiểu có điều kiện trên
những thành phần còn bật, không phải thuộc tính tuyệt đối của toán tử.

## Tái lập và resume

`run_config.json` lưu tham số, source hashes và run hash. `runs/` chứa nghiệm,
lịch sử hội tụ, cấu hình, lời gọi toán tử và audit LKH từng lượt.
`archive/experiment_snapshots/mmga_ablation/` giữ source của lần chạy.

Runner đọc lại nghiệm hoàn tất để resume và từ chối trộn kết quả khác source
hoặc cấu hình. Khi thay tham số/source, dùng `--output` trỏ đến thư mục mới.
Các file CSV tổng hợp có thể được tạo lại từ JSON từng lượt.

Kiểm thử:

```powershell
$env:PYTHONPATH = "code"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Sắp xếp lại các file cũ

Module bán kính truyền thông ở `code/`; script chạy/vẽ/tạo PDF ở `scripts/`;
kiểm thử bán kính ở `tests/`; hướng dẫn ở `docs/RADIUS_USAGE.txt`.
PDF nhận xét nằm trong `../result/nhan_xet/`; báo cáo tổng hợp cũ ở
`../result/reports/`. Snapshot code của thí nghiệm cũ được chuyển nguyên trạng
sang `archive/experiment_snapshots/<tên thí nghiệm>/code/`.
`FILE_RELOCATION_MANIFEST.json` ghi đường dẫn cũ/mới để tra cứu; hash file
trong manifest là hash trước khi sửa đường dẫn import sau khi di chuyển.
