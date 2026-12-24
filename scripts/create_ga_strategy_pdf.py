"""Create a Vietnamese, text-based PDF briefing for slide generation."""

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "code"))
from pathlib import Path
import textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parents[2] / "result" / "nhan_xet"
OUTPUT = ROOT/'GA_thuong_chien_luoc_va_prompt_slide.pdf'
plt.rcParams.update({'font.family':'DejaVu Sans', 'pdf.fonttype':42})

PAGES = [
('Chiến lược GA thường ban đầu', 'TÀI LIỆU ĐẦU VÀO ĐỂ TẠO SLIDE', [
('Phạm vi', 'Trình bày GA độc lập trong auv_ga.py, lớp GAAlgorithm, đang được gắn nhãn GA trong thí nghiệm. Không trình bày chiến lược của auv_mm_ga.py, không dùng DQN và không xét bán kính truyền thông.'),
('Bài toán', 'Phân công N cảm biến cho M AUV và xác định thứ tự ghé thăm cho từng AUV. Mọi AUV xuất phát từ depot chung, thu thập tại tâm cảm biến được giao rồi quay về depot. Mỗi cảm biến thuộc đúng một AUV; có thể có AUV không nhận nhiệm vụ.'),
('Mục tiêu', 'Tối thiểu hóa makespan: thời gian hoàn thành của AUV chậm nhất. Mục tiêu không phải tổng thời gian của đội AUV. Không cộng năng lượng hay thời gian phục vụ trong phiên bản này.'),
('Ý tưởng chủ đạo', 'GA tìm cách chia nhiệm vụ; bộ định tuyến LKH sắp xếp thứ tự ghé thăm cho từng tập cảm biến. Đột biến và tìm kiếm cục bộ ưu tiên giảm tải tuyến đang quyết định makespan.'),
('Lưu ý tên gọi', 'Tên “GA thường” ở đây là tên đối chứng trong dự án. Mã GA này đã có khởi tạo lai và tìm kiếm cục bộ; không nên giới thiệu là GA cổ điển chỉ có chọn lọc, lai ghép và đột biến.')]),
('Mô hình nghiệm và đánh giá', 'PHÂN CÔNG BÊN NGOÀI — ĐỊNH TUYẾN BÊN TRONG', [
('Đầu vào', 'Ma trận D kích thước (N+1) × (N+1), tính bằng giây; chỉ số 0 là depot, 1…N là cảm biến. D được tính trước từ môi trường và trường dòng chảy. D có hướng: D[i,j] có thể khác D[j,i]. GA không chạy lại A* mỗi thế hệ.'),
('Nhiễm sắc thể', 'c = [c₁, …, cₙ], trong đó cᵢ thuộc {0, …, M−1} là AUV sở hữu cảm biến i. Depot không có gene. Ví dụ N=6, M=2: c=[0,0,1,1,0,1] giao {1,2,5} cho AUV 0 và {3,4,6} cho AUV 1.'),
('Giải mã', 'Với mỗi AUV k, lấy tập Sₖ = {i | cᵢ=k}, rồi gọi bộ định tuyến để tạo hành trình kín 0 → các cảm biến trong Sₖ → 0. Gene thể hiện chủ sở hữu, không thể hiện trực tiếp thứ tự thăm.'),
('Hàm mục tiêu và fitness', 'Tₖ = tổng D[u,v] trên các chặng của hành trình AUV k. Cmax(c) = maxₖ Tₖ. Fitness(c) = −Cmax(c); fitness lớn hơn tương ứng makespan nhỏ hơn. AUV rỗng có thời gian 0.'),
('LKH và bộ nhớ đệm', 'Backend mặc định là LKH thông qua elkai. LKH là bộ giải heuristic, không bảo đảm tối ưu toàn cục. Mã lưu đánh giá theo nhiễm sắc thể và cache tuyến để tránh tính lặp; không mô tả Held–Karp hoặc 2-opt của backend chẩn đoán như quy trình LKH mặc định.')]),
('Khởi tạo quần thể 40 / 40 / 20', 'TẠO NGHIỆM CÓ CẤU TRÚC VÀ DUY TRÌ ĐA DẠNG', [
('40% phân cụm', 'Dùng khoảng cách đối xứng hóa (D[i,j]+D[j,i])/2 chỉ cho bước phân cụm. Chọn tâm đầu ngẫu nhiên, các tâm tiếp theo xa nhất so với tâm đã chọn, rồi gán cảm biến vào tâm gần nhất. Ngẫu nhiên hóa nhãn AUV và cách xử lý hòa để tạo nhiều nghiệm.'),
('40% tham lam theo makespan toàn đội', 'Xáo trộn thứ tự cảm biến. Với mỗi cảm biến, thử thêm vào từng AUV và tính lại tuyến của AUV đó. Chọn AUV khiến makespan toàn đội nhỏ nhất sau khi thêm; nếu hòa thì chọn ngẫu nhiên. Không chỉ chọn AUV gần cảm biến nhất.'),
('20% ngẫu nhiên', 'Gán độc lập mỗi cảm biến cho một AUV ngẫu nhiên. Nhóm này mở rộng vùng tìm kiếm và giúp giảm phụ thuộc vào cấu trúc của nghiệm phân cụm hoặc tham lam.'),
('Với quần thể 100', 'Khởi tạo 40 nghiệm phân cụm, 40 nghiệm tham lam và 20 nghiệm ngẫu nhiên, sau đó xáo trộn quần thể. Các nghiệm dùng chung bộ định tuyến và cùng hàm mục tiêu.'),
('Thông điệp cho slide', 'Phân cụm cung cấp cấu trúc; tham lam cung cấp nghiệm chất lượng ban đầu; ngẫu nhiên cung cấp đa dạng. Đây là lý do khởi tạo không dùng 100% ngẫu nhiên.')]),
('Các toán tử tiến hóa', 'GIỮ CỤM TỐT — ĐIỀU CHỈNH PHÂN CÔNG', [
('Chọn lọc tournament, kích thước 5', 'Mỗi lần chọn một cha/mẹ: lấy ngẫu nhiên 5 cá thể không lặp trong quần thể, rồi lấy cá thể có fitness lớn nhất. Các cha/mẹ được sao chép trước khi tạo con.'),
('Lai ghép theo cụm, xác suất 0,85', 'Chọn ngẫu nhiên một nhãn AUV q. Con thứ nhất giữ nguyên chính xác tập cảm biến thuộc q của cha thứ nhất; các gene ngoài cụm lấy từ cha thứ hai. Nếu gene từ cha thứ hai bằng q thì dùng nhãn không-q của cha thứ nhất để không thêm cảm biến vào cụm đã giữ. Con thứ hai làm đối xứng.'),
('Ví dụ lai ghép với q=0', 'Cha A=[0,0,1,1,2,2], cha B=[1,0,0,2,2,1]. Khi thực hiện lai ghép: con A=[0,0,1,2,2,1], con B=[1,0,0,1,2,2]. Các nhãn này là AUV; chỉ số gene là cảm biến.'),
('Đột biến định hướng tải, xác suất 0,25', 'Tìm AUV có thời gian tuyến lớn nhất và AUV khác có thời gian nhỏ nhất. Chọn ngẫu nhiên một cảm biến từ tuyến dài nhất để chuyển sang tuyến ngắn nhất. Tính lại makespan và chỉ chấp nhận nếu giảm nghiêm ngặt.'),
('Điểm cần nói đúng', '0,25 là xác suất áp dụng đột biến cho một cá thể con, không phải xác suất thay đổi từng gene. Chuyển nhiệm vụ từ tuyến dài sang tuyến ngắn chưa chắc cải thiện; vì vậy phải đánh giá lại trước khi chấp nhận.')]),
('Elitism và tìm kiếm cục bộ', 'BẢO TOÀN NGHIỆM TỐT NHẤT VÀ TINH CHỈNH', [
('Elitism', 'Mỗi thế hệ mới bắt đầu bằng một bản sao nghiệm tốt nhất toàn cục. Phần còn lại được tạo bằng chọn lọc, lai ghép và đột biến. Nghiệm tốt nhất chỉ được cập nhật khi fitness tăng.'),
('Khi nào tìm kiếm cục bộ?', 'Áp dụng cho nghiệm tốt nhất mỗi 5 thế hệ và ở thế hệ cuối. Sau tinh chỉnh, chèn nghiệm này vào vị trí elite của quần thể mới để tiếp tục tham gia chọn lọc.'),
('Bước 1: relocate', 'Xác định AUV có tuyến dài nhất; sắp các AUV nhận theo thời gian tuyến tăng dần. Thử chuyển từng cảm biến từ tuyến dài nhất sang từng AUV nhận. Trả về ngay phép chuyển đầu tiên làm giảm makespan.'),
('Bước 2: swap có giới hạn', 'Nếu relocate không cải thiện, thử hoán đổi cảm biến giữa AUV có tuyến dài nhất và các AUV khác. Chỉ xét tối đa 8 cảm biến đầu trong danh sách của mỗi bên. Trả về ngay phép đổi đầu tiên cải thiện; nếu không có thì giữ nguyên.'),
('Không nhầm với MM-GA', 'Một lần gọi local_search chỉ nhận tối đa một phép cải thiện, ưu tiên relocate rồi swap. Không mô tả thành VND nhiều lân cận lặp đến cực tiểu cục bộ hoặc cơ chế khởi động lại của MM-GA.'),
('Tính chất hội tụ', 'Với đánh giá đã lưu và elitism, makespan tốt nhất được ghi nhận không tăng theo thế hệ. Điều này không có nghĩa GA bảo đảm tìm được tối ưu toàn cục.')]),
('Quy trình và tham số', 'NỘI DUNG CHO SƠ ĐỒ LUỒNG VÀ GIẢ MÃ', [
('Luồng chính', 'Nạp D và số AUV → khởi tạo 40/40/20 → đánh giá, lưu elite → lặp thế hệ: giữ elite, chọn cha/mẹ, lai ghép, đột biến, đánh giá → cập nhật best → local search mỗi 5 thế hệ / thế hệ cuối → ghi lịch sử → xuất nghiệm tốt nhất.'),
('Giả mã để đưa lên slide', 'P ← Khởi_tạo(); best ← tốt_nhất(P). Với g=1…G: Q ← [best]; lặp đến khi đủ kích thước Q: chọn 2 cha/mẹ, tạo 2 con và đột biến; best ← tốt_hơn(best, tốt_nhất(Q)); nếu g chia hết cho 5 hoặc g=G: best ← LocalSearch(best), Q[0] ← best; P ← Q; ghi Cmax(best). Trả về best và các tuyến kín.'),
('Tham số chính', 'Quần thể: 100. Số thế hệ: 150. Tournament: 5. Lai ghép: 0,85. Đột biến: 0,25. Local search: mỗi 5 thế hệ và thế hệ cuối. Giới hạn swap: 8 cảm biến mỗi phía.'),
('Phân biệt mặc định và thí nghiệm', 'GAAlgorithm mặc định lkh_runs=5. Các thí nghiệm GA/MM-GA đã lưu dùng lkh_runs=2 để thống nhất cấu hình định tuyến. Seeds đã dùng: 42, 43, 44; bộ dữ liệu cố định 20 cảm biến, 4 AUV. Không coi các số cấu hình này là đặc tính bắt buộc của mọi GA.'),
('Đầu ra và giới hạn', 'Đầu ra: phân công, thứ tự tuyến của từng AUV, thời gian về depot, makespan, fitness, lịch sử và thời gian chạy. Chi phí tăng theo số lần đánh giá và giải tuyến. Tìm kiếm tập trung vào tuyến dài nhất có thể bỏ qua cải thiện cần nhiều bước trung gian.')]),
('Prompt tạo slide — có thể sao chép', 'PHẦN 1 / 2: MỤC TIÊU VÀ BỐ CỤC', [
('Vai trò và nhiệm vụ', 'Bạn là người thiết kế slide học thuật về tối ưu phân công đa AUV. Hãy dùng tài liệu PDF này làm nguồn nội dung để tạo bài thuyết trình tiếng Việt gồm 10 slide về GA độc lập ban đầu trong dự án. Người nghe hiểu cơ bản về thuật toán tối ưu nhưng chưa đọc mã nguồn. Mục tiêu là giải thích rõ nghiệm được mã hóa, đánh giá và cải thiện như thế nào.'),
('Slide 1–3', '1. Bài toán đa AUV và mục tiêu makespan. 2. Đầu vào D có hướng, depot chung, tuyến kín và giả thiết. 3. Nhiễm sắc thể gán cảm biến cho AUV; minh họa 6 cảm biến, 2 AUV bằng màu và chỉ số rõ ràng.'),
('Slide 4–6', '4. Sơ đồ kiến trúc GA phân công → LKH định tuyến → makespan → fitness. 5. Khởi tạo 40% phân cụm, 40% tham lam, 20% ngẫu nhiên và vai trò từng nhóm. 6. Tournament kích thước 5 và lai ghép theo cụm; dùng đúng ví dụ cha/con trong tài liệu.'),
('Slide 7–10', '7. Đột biến chuyển một cảm biến từ tuyến dài nhất sang tuyến ngắn nhất, chỉ chấp nhận khi makespan giảm. 8. Elitism và local search: relocate trước, swap sau; lịch mỗi 5 thế hệ. 9. Sơ đồ luồng toàn thuật toán và bảng tham số. 10. Điểm mạnh, giới hạn và thông điệp kết luận.'),
('Định dạng đầu ra mong muốn', 'Với mỗi slide, cung cấp: tiêu đề; thông điệp chính một câu; 3–5 ý ngắn; mô tả hình minh họa; lời thuyết trình 45–60 giây. Giữ ký hiệu N, M, D, Tₖ và Cmax nhất quán trong toàn bộ bài.')]),
('Prompt tạo slide — yêu cầu chính xác', 'PHẦN 2 / 2: MINH HỌA, PHẠM VI VÀ NGUỒN', [
('Yêu cầu thiết kế', 'Dùng nền sáng, chữ lớn, ít chữ trên mỗi slide. Dùng màu cố định cho từng AUV. Ưu tiên hình phân công, tuyến quay về depot, sơ đồ vòng lặp và hình trước/sau chuyển cảm biến. Chú thích rõ cảm biến, depot, gene và AUV. Công thức phải có diễn giải bằng lời.'),
('Ràng buộc nội dung', 'Không thay GA này bằng MM-GA. Không thêm DQN, QRDQN, bán kính truyền thông hoặc tối ưu năng lượng. Không gọi nhiễm sắc thể là hoán vị đường đi. Không gọi khởi tạo phân cụm là K-means. Không gọi LKH là bộ giải tối ưu chính xác. Không mô tả đột biến 0,25 là theo từng gene.'),
('Ràng buộc về kết quả', 'Không tự tạo số liệu thực nghiệm, biểu đồ hội tụ hay tuyên bố tốt hơn thuật toán khác. Nếu cần ví dụ số để giảng giải makespan, ghi rõ “ví dụ minh họa”, không gắn nhãn kết quả thực nghiệm. Phân biệt lkh_runs mặc định 5 với cấu hình thí nghiệm đã dùng 2.'),
('Tự kiểm tra trước khi hoàn tất', 'Mỗi cảm biến được giao đúng một AUV? Mỗi tuyến có quay về depot? Cmax là giá trị lớn nhất thay vì tổng? Cụm được chọn trong lai ghép có giữ nguyên thành viên? Local search nhận phép cải thiện đầu tiên? Các khái niệm đều nhất quán với tài liệu?'),
('Nguồn đối chiếu trong dự án', 'auv_ga.py: GAAlgorithm và các toán tử; first-routing.py: PopulationInitializer; routing_makespan.py: mô hình gán và mục tiêu; lkh_routing.py: backend định tuyến; result/mm_ga_tournament_42_43_44/run_config.json: cấu hình thí nghiệm. Các file Python nằm trong QRDQN-for-multi-AUVs-task-allocation/.'),
('Thông tin tài liệu', 'Biên soạn ngày 03/12/2026 từ mã hiện có trong workspace. Tài liệu mô tả triển khai hiện tại được gắn nhãn GA; không khẳng định tái dựng mọi phiên bản lịch sử trước đó.')])
]


def main():
    with PdfPages(OUTPUT) as pdf:
        pdf.infodict().update(Title='Chiến lược GA thường ban đầu — Tài liệu và prompt tạo slide', Author='Tài liệu dự án multi-AUV', Subject='GAAlgorithm: phân công cảm biến, LKH và makespan')
        for number,(title,kicker,sections) in enumerate(PAGES,1):
            fig=plt.figure(figsize=(8.27,11.69),facecolor='white')
            fig.text(.085,.95,kicker,fontsize=9,color='#2878B5',weight='bold')
            fig.text(.085,.913,title,fontsize=20,weight='bold',color='#16324F')
            y=.856
            for heading,body in sections:
                fig.text(.085,y,heading,fontsize=11.5,weight='bold',color='#16324F',va='top')
                y-=.025
                wrapped=textwrap.wrap(body,width=91,break_long_words=False,break_on_hyphens=False)
                fig.text(.085,y,'\n'.join(wrapped),fontsize=10,linespacing=1.5,va='top',color='#25313C')
                y-=len(wrapped)*.018+.023
            if y < .07:
                raise RuntimeError(f'Page {number} overflows: {y}')
            fig.text(.085,.04,'GA thường • Phân công đa AUV • Không xét bán kính',fontsize=8,color='#64748B')
            fig.text(.915,.04,f'{number} / {len(PAGES)}',fontsize=8,ha='right',color='#64748B')
            pdf.savefig(fig)
            if number in [1,4,7]:
                fig.savefig(ROOT/f'ga_pdf_preview_{number}.png',dpi=100)
            plt.close(fig)
    print(OUTPUT)


if __name__=='__main__':
    main()
