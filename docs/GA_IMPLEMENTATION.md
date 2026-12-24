# GA độc lập theo slide Multi_AUV_Updated_Delay_Objective_2026

Triển khai trong `auv_ga.py`, dựa trên phần GA độc lập ở slide 35–44 của file người dùng cung cấp. Các bảng lịch sử trong slide không được dùng như kết quả kiểm thử của mã mới.

Phần khởi tạo được tách riêng trong `first-routing.py`: `PopulationInitializer`
thực hiện gom cụm, greedy và ngẫu nhiên. Hàm `initialize_population(evaluator,
pop_size=100, seed=42, rng=None)` trả `(population, counts)` và dùng độc lập với
vòng tiến hóa. `auv_ga.py` chỉ nạp module này và gọi lại, truyền chung evaluator
và RNG để giữ nguyên bộ giải tuyến cũng như chuỗi ngẫu nhiên theo seed.
Do tên file có dấu `-`, module được nạp qua `importlib.util` bằng đường dẫn
tương đối với `auv_ga.py`, không phụ thuộc thư mục chạy lệnh.

## Đối chiếu thuật toán

| Slide | Nội dung | Triển khai |
|---|---|---|
| 37–38 | Gene là nhãn AUV; tuyến được tính riêng | Chromosome có N gene, `c[i]` giao cảm biến có chỉ số ma trận `i+1` cho AUV đó |
| 39 | Quần thể 100, khởi tạo 40/40/20 | `initialize_population()`: 40 gom cụm, 40 greedy, 20 ngẫu nhiên |
| 39 | Gom cụm bằng `S=(D+D.T)/2` | `_cluster_seed()`: chọn tâm đầu ngẫu nhiên, các tâm sau theo farthest-first, gán tâm gần nhất; không đối xứng hóa chi phí đánh giá |
| 39 | Greedy xét makespan toàn đội | `_greedy_seed()`: xáo trộn cảm biến, thử từng AUV, tính lại tuyến ứng viên và chọn min của max thời gian tất cả AUV |
| 40 | Fitness âm makespan | `fitness(c) = -makespan(c)` |
| 41 | Tournament 5 | Lấy ngẫu nhiên 5 cá thể, chọn cá thể có fitness cao nhất trong nhóm được lấy |
| 41 | Lai cụm, xác suất 0,85 | `cluster_crossover()`: chọn nhãn q, bảo toàn chính xác nhóm q của donor trong mỗi con; các gene khác lấy từ parent còn lại nếu không làm mở rộng cụm q |
| 41 | Đột biến theo tải, xác suất 0,25 | Một lần thử trên mỗi con được chọn: chuyển một cảm biến từ tuyến lâu nhất sang tuyến ngắn nhất; chỉ nhận nếu makespan tính lại giảm |
| 41 | Elitism | Giữ bản sao nghiệm tốt nhất toàn cục khi tạo thế hệ mới |
| 42 | Local search mỗi 5 thế hệ và thế hệ cuối | `local_search()`: first-improvement relocate từ tuyến lâu nhất; nếu không được thì bounded swap với tuyến khác |
| 42 | Giới hạn số nút trong swap | `swap_node_limit=8` cho mỗi nhóm được xét; đây là lựa chọn triển khai vì slide không chỉ định con số |
| 43 | 150 thế hệ; 5 lượt LKH | Mặc định `n_generations=150`, `lkh_runs=5` |

Nếu thay quần thể thành giá trị không chia hết cho 5, số cá thể gom cụm và greedy được làm tròn xuống; phần còn lại là ngẫu nhiên. Không bắt buộc mọi AUV đều nhận cảm biến, phù hợp ràng buộc của dự án hiện tại.

## Giữ các yêu cầu hiện hành của dự án

Slide có mô tả tuyến mở giữa cảm biến và báo cáo năng lượng phụ. Theo các yêu cầu trước của người dùng, bản triển khai giữ **tuyến khép kín qua depot 0** và **không khôi phục năng lượng**:

```text
T_k = D[0, i1] + ... + D[im, 0]
fitness = -max_k T_k
```

Một cảm biến vẫn tính cả chặng đi và về; AUV rỗng có thời gian 0. Chi phí có hướng được giữ nguyên. `S` chỉ dùng để khởi tạo cụm.

GA này là baseline độc lập, không thay thế GA nhỏ trong `makespan_rl.py` và không thay đổi reward NDQN/QRDQN. Theo yêu cầu so sánh mới, `run_default.py` hiện chạy cả GA, NDQN và QRDQN trên cùng scenario/seed. Pipeline `train_model.py` riêng vẫn dành cho hai mô hình DRL.

Trong phép so sánh bằng `run_default.py`, cả ba bắt buộc dùng backend **LKH native** và cùng `--lkh-runs 2` (`--route-passes` là alias cũ). GA nhỏ, reward và đánh giá cuối của DQN cũng dùng LKH. Seed LKH được suy ra từ hash ma trận và tập sensor, nên cùng một phân công có cùng chi phí giữa các thuật toán, kể cả khi cache bị thay thế. Cấu hình `auv_ga.py` riêng giữ mặc định 5 runs theo slide. Xem `COMPARISON_GUIDE.md` và `LKH_IMPLEMENTATION.md`.

## Bộ giải tuyến

- `--route-backend lkh`: bắt buộc có `elkai`, chạy LKH 5 lượt mặc định trên ma trận con có cả depot; nếu thiếu thư viện thì báo lỗi rõ ràng.
- `--route-backend shared`: backend cũ chỉ giữ để kiểm tra chẩn đoán, không phải bộ giải đang dùng trong thí nghiệm DQN và không được ghi nhãn LKH.
- `--route-backend lkh` là mặc định và không fallback. `auto` chỉ còn là tùy chọn chẩn đoán được yêu cầu rõ ràng.

LKH nhận ma trận số nguyên sau khi scale, nhưng thời gian cuối được cộng trên `D` số thực gốc. Tour được xoay để bắt đầu ở depot và khép lại tại depot. Có kiểm tra tour không mất/trùng nút. LKH vẫn là heuristic; RNG bên trong được điều khiển bằng seed riêng cố định cho từng tập sensor và ma trận, tách khỏi seed của toán tử GA.

Cache giữ cả fitness lẫn tuyến của từng chromosome đã đánh giá để kết quả được chấp nhận không thay đổi khi cache tuyến bị đẩy ra. Độ lớn cache chromosome tăng theo số cá thể khác nhau được thăm; quần thể 100 × 150 phù hợp bài toán 20 cảm biến, nhưng cần cân nhắc bộ nhớ nếu tăng mạnh ngân sách.

## Cách chạy

Chạy từ thư mục dự án trên dataset đã có:

```powershell
python code/auv_ga.py --dataset-dir ../dataset --scenario-id 0 --route-backend lkh
python code/auv_ga.py --dataset-dir ../dataset --scenario-id 0 --route-backend lkh --lkh-runs 5
```

LKH native hiện là phụ thuộc bắt buộc của các entry point thí nghiệm. Trên Python 3.14/Windows đã biên dịch nguồn elkai 2.0.1 bằng MinGW để xử lý lỗi metadata của gói PyPI. Xem `third_party/LOCAL_CHANGES.md`; không có thay đổi thuật toán LKH trong bản vá quản lý tham chiếu Python.

API Python:

```python
from auv_ga import GAAlgorithm

ga = GAAlgorithm(delay_matrix, n_auvs=4, route_backend="lkh")
result = ga.run()
print(result.assignment, result.makespan_s, result.fitness)
```

Kết quả lưu tại `../result/ga/ga_solution.json`: phân công, tuyến từng AUV, makespan, fitness, lịch sử best-so-far, backend, cấu hình, hash ma trận và thời gian chạy. Runtime chỉ đo GA, không bao gồm đọc dataset hoặc A* bổ sung depot.

## Kiểm tra

`tests/test_standalone_ga.py` kiểm tra các tỷ lệ/quy tắc GA, fitness có hướng, greedy theo makespan thay vì tải đếm nút, bảo toàn cụm lai, chỉ nhận đột biến cải thiện, relocate và swap, elitism, lịch chạy local search, tái lập seed với backend shared, N=1, AUV dư và CLI xuất JSON.

Adapter có kiểm thử giả lập để xác nhận ánh xạ, và `tests/test_lkh_routing.py` thực thi solver C thật: hướng cạnh, depot, cộng chi phí số thực, tái lập khi cache eviction, tương tác giữa evaluator và reward từng bước. Mỗi lượt thực nghiệm lưu số lần gọi native và hash binary trong `routing_audit.json`.

Kết quả kiểm tra sau chuyển sang LKH: **46 test thành công**. Các thử nghiệm backend cũ chỉ là kiểm tra chẩn đoán; không dùng kết quả đó trong báo cáo LKH hiện hành. Các thí nghiệm mới của cả ba thuật toán lưu riêng tại `../result/LKH_experiments/`.
