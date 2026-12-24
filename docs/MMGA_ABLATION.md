# Ablation tạm: 40 sensor / 10 AUV

Chỉ dùng một ma trận, seed môi trường 45, ba seed tối ưu 42/43/44.
Tám biến thể, mỗi bản 150 vòng chọn cặp bố mẹ và quần thể 100: tổng 24 lượt.

Chạy từ thư mục gốc dự án:

```powershell
.\.venv\Scripts\python.exe scripts/run_mmga_ablation.py --configs 40n_10a --scenarios 1 --seeds 42 43 44 --workers 4
.\.venv\Scripts\python.exe scripts/create_mmga_ablation_report.py
```

Đầu ra: `../result/mmga_ablation_40n_10a/`.
Báo cáo: `ABLATION_STUDY_mmGA_40sensor_10AUV.pdf`. PNG/SVG trong `plots/`.

## Thiết kế

Dùng bản sao ma trận 40 sensor seed45 hiện có, giữ nguyên sensor và hải lưu,
chỉ đổi số AUV từ 5 sang 10 trong metadata. Không sinh lại môi trường.
Bản sao và hash nguồn nằm ở `dataset/`; nguồn gốc ghi trong metadata.
Mục tiêu là makespan ghé tâm sensor, có hướng và quay về depot;
không áp dụng hậu xử lý bán kính truyền thông trong ablation này.

Các bản: Full, No mEAX, No mutation, No VND, No restart, No diversity rank,
Random parents, No mEAX + no VND.

- No VND tắt toàn bộ khối, cả sinh con lẫn restart; không tách từng lân cận.
  LKH trong từng tuyến vẫn giữ ở mọi bản.
- No mutation tắt cả đột biến theo xác suất lẫn đột biến bắt buộc.
- No mEAX truyền hai bố mẹ nguyên trạng sang pipeline còn lại, giữ quy tắc
  ép đột biến cá thể trùng quần thể. Số con thực tế có thể khác bản Full.
- No restart dùng ngưỡng đình trệ lớn hơn toàn bộ ngân sách vòng lặp.
- No diversity rank chỉ dùng chất lượng cho survivor, vẫn giữ dedup và elitism.
- Random parents thay tournament size 5 bằng chọn hai cá thể ngẫu nhiên.

Mọi bản cùng seed có chung quần thể ban đầu và ma trận. Runner và report kiểm
tra hash, số lời gọi toán tử đã tắt, độ hợp lệ và hội tụ không tăng của nghiệm.
Cùng seed không đồng nghĩa chuỗi ngẫu nhiên về sau giống nhau.

## Diễn giải và tái lập

Báo cáo dùng mean và SD qua ba seed tối ưu trên cùng ma trận; không đưa khoảng
tin cậy giữa môi trường hoặc kiểm định ý nghĩa thống kê. Kết quả chỉ phản ánh
trường hợp đã chạy. 150 vòng chọn cặp không phải 150 thế hệ thay toàn bộ quần thể;
chi phí mỗi vòng có thể khác. Đối chiếu thời gian chịu ảnh hưởng bốn worker đồng thời.

`run_config.json` giữ tham số và source hashes. `runs/` giữ từng nghiệm, lịch sử
và audit. CSV tổng hợp tái tạo từ JSON từng lượt. Runner có resume, từ chối trộn
kết quả khác source/config; dùng `--output` mới nếu thay code hoặc tham số.
Snapshot source hiện tại: `archive/experiment_snapshots/mmga_ablation_40n_10a/`.

Đợt cũ hai cấu hình đã dừng theo yêu cầu thu hẹp; dữ liệu một phần giữ riêng
ở `../result/mmga_ablation/` và không dùng trong báo cáo hiện tại.

Module bán kính ở `code/`, script vẽ/tạo PDF ở `scripts/`, kiểm thử ở `tests/`.
Hướng dẫn: `docs/RADIUS_USAGE.txt`. Snapshot cũ chuyển nguyên trạng sang
`archive/experiment_snapshots/`. Bản đồ đường dẫn cũ/mới ở
`docs/FILE_RELOCATION_MANIFEST.json`.
