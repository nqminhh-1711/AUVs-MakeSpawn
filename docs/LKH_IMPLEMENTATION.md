# Bộ giải tuyến LKH dùng chung cho GA và DQN

`lkh_routing.py` là bộ đánh giá hiện hành. Sau mỗi quyết định phân công của DQN,
môi trường hoàn thiện hậu tố bằng phương án GA, giải tuyến khép kín về depot cho
từng AUV bằng LKH và tính makespan. Reward bằng chênh lệch makespan chuẩn hóa;
GA nhỏ, train, evaluation và incumbent đều dùng cùng evaluator.

- Tuyến từ 2 sensor trở lên: cache miss luôn gọi hàm C native `solve_problem`.
- Tuyến rỗng hoặc một sensor: chỉ có một tuyến khép kín khả dĩ, tính trực tiếp.
- LKH nhận bài toán ATSP với ma trận thời gian có hướng, không đối xứng hóa.
- Số lần tìm kiếm mặc định là `--lkh-runs 2`; `--route-passes` là alias cũ.
- Trọng số được nhân hệ số chung cho toàn ma trận, làm tròn số nguyên với trọng
  số tối đa 1.000.000 để kiểm soát giới hạn số nguyên. Chi phí trả về luôn cộng
  từ ma trận thời gian số thực gốc và gồm chặng về depot.
- Seed mỗi tập sensor được suy ra từ SHA-256 của ma trận và danh sách sensor đã
  sắp xếp. Vì vậy cache eviction không làm đổi hàm mục tiêu, và các thuật toán
  đánh giá cùng phân công theo cùng chi phí tuyến.
- Cache LRU tối đa 20.000 tuyến/evaluator. Cache tái sử dụng nghiệm LKH đã giải;
  nó không thay LKH bằng Held–Karp, insertion hoặc 2-opt.
- Thiếu LKH native thì các entry point thí nghiệm báo lỗi; không gắn nhãn LKH
  cho kết quả từ backend khác.

Lưu `routing_audit.json` cho mỗi lượt với số lần gọi native, thời gian native,
cache hit/miss, số tuyến tầm thường, số LKH runs, hệ số nguyên hóa, hash ma trận,
đường dẫn và SHA-256 của binary, cùng `fallback=false`.

Mã nguồn và hướng dẫn biên dịch ở [third_party/LOCAL_CHANGES.md](third_party/LOCAL_CHANGES.md).
Giấy phép gốc đi kèm ở [LICENSE](third_party/elkai-2.0.1/LICENSE).

## Ch?y th? nghi?m

```powershell
.\.venv\Scripts\python.exe run_default.py
```

Xem `how_to_run_code.txt` ?? ch?n c?u h?nh v? th? m?c k?t qu? m?i.

## Kiểm tra

`tests/test_lkh_routing.py` kiểm tra gọi solver thực, hướng cạnh, chặng về depot,
chi phí số thực, cache eviction, tương tác giữa evaluator và reward từng bước.
LKH là heuristic trên trọng số nguyên hóa; không tuyên bố tối ưu toàn cục.
