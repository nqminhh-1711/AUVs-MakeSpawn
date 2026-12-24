"""Export the code-based DQN review to a Vietnamese PDF."""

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
OUT = ROOT/'Nhan_xet_DQN_va_nguyen_nhan_toi_uu_kem.pdf'
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42})

PAGES = [
('Vì sao DQN tối ưu còn kém?', [
('Nhận định chính', 'Có liên quan đến việc học Q, nhưng chưa thấy công thức reward hay cập nhật Q bị sai dấu. Vấn đề rõ hơn là cách thiết kế bài toán khiến Q rất khó học, trong khi GA được trang bị các phép cải thiện phù hợp trực tiếp với bài toán.'),
('Cơ sở phân tích', 'Đã đọc UWSNTaskAllocationEnv, build_model(), MSEDQN.train() và kiểm tra các kết quả đánh giá đã lưu. Phân tích này phân biệt điều đã thấy trong dữ liệu với các nguyên nhân cần thí nghiệm để xác nhận. Đây là nhận xét về triển khai hiện tại, không phải kết luận rằng DQN luôn thua GA.'),
('1. Policy khác với nghiệm tốt nhất từng gặp', 'Policy là mạng chọn hành động dựa trên Q. Incumbent là nghiệm tốt nhất từng gặp, kể cả nghiệm xuất hiện khi hành động được chọn ngẫu nhiên hoặc khi mới sửa một phần phân công GA. Hai kết quả này không đồng nhất.'),
('Bằng chứng ở seed 42, không xét bán kính', '                                          GA-NDQN          GA-QRDQN\nGA nhỏ khởi tạo                       3.023,64 s         3.023,64 s\nNghiệm tốt nhất từng gặp          2.862,58 s         2.862,58 s\nPolicy tốt nhất tại mốc đánh giá  3.417,30 s         3.361,82 s'),
('Ý nghĩa', 'Policy được đánh giá còn kém hơn chính GA khởi tạo. Đường incumbent giảm chưa đủ chứng minh mạng Q đang học tốt: chương trình có thể tìm được nghiệm tốt nhờ khám phá nhưng mạng chưa tái tạo được khi chạy thuần theo policy. Ở QRDQN seed 43, nghiệm cuối vẫn có nguồn là GA, tức chưa tìm được nghiệm tốt hơn GA khởi tạo.'),
('Cách đọc số policy', 'Các giá trị policy là xấp xỉ, suy ra từ reward đánh giá trong best_model/evaluations.npz và hệ số chuẩn hóa của môi trường. Đây là policy tốt nhất tại các mốc đánh giá đã lưu, không phải khẳng định tốt nhất ở mọi thời điểm huấn luyện.')]),
('Reward đúng, tín hiệu khó học', [
('2. Công thức hiện tại', 'Trong makespan_rl.py, reward được tính là r_t = (C_(t−1) − C_t) / S. C_t là makespan sau hành động; S là hệ số chuẩn hóa cố định. Với gamma = 1, tổng reward của một episode bằng (C_GA − C_cuối) / S.'),
('Hệ quả', 'Tối đa hóa tổng reward tương đương tối thiểu hóa makespan cuối. Vì vậy chưa có lý do để đổi dấu reward hoặc thay reward tùy tiện. Q là ước lượng tổng reward tương lai; nó không phải chính makespan tức thời hay một điểm số do ta gán thủ công cho từng hành động.'),
('Khó khăn từ hàm max — ví dụ minh họa', 'Giả sử thời gian bốn AUV là [3000, 2400, 2300, 2200] giây. Một hành động giảm AUV thứ hai từ 2400 xuống 2100 giây vẫn cho reward bằng 0 nếu AUV thứ nhất giữ nguyên 3000 giây. Hành động có thể tạo điều kiện cho phép chuyển tiếp theo, nhưng lợi ích chưa xuất hiện ngay.'),
('Khác biệt với GA', 'GA cũng dùng makespan, nhưng các toán tử chủ động tìm tuyến dài nhất rồi thử chuyển hoặc đổi cảm biến. DQN phải học ra quy tắc đó từ dữ liệu. Không phải mọi hành động đều cho reward bằng 0; vấn đề là các thay đổi chưa ảnh hưởng tuyến quyết định makespan có thể không tạo tín hiệu ngay.'),
('Độ lớn reward', 'Hệ số chuẩn hóa của dữ liệu hiện tại khoảng 26.683 giây. Cải thiện 100 giây chỉ tạo reward khoảng 0,00375. Scale không làm sai mục tiêu, nhưng cần đo sai số dự đoán Q để biết mạng có đủ chính xác khi phân biệt hành động hay không.'),
('Mức độ chắc chắn', 'Reward đúng mục tiêu là kết luận từ công thức. Nhận định rằng độ lớn reward làm học khó hơn là giả thuyết cần kiểm chứng; hiện chưa có phép đo trực tiếp đủ để kết luận đây là nguyên nhân chính.')]),
('Hạn chế của hành động và trạng thái', [
('3. DQN đang xây lại phân công tuần tự', 'Trong step(), hành động chỉ có nghĩa: gán cảm biến tiếp theo, theo thứ tự cố định, cho AUV nào. Episode đi từ cảm biến 1 đến 20. Khi đã quyết định cảm biến đầu, mạng không thể quay lại sửa nó trong episode đó.'),
('GA có các phép sửa nghiệm phù hợp hơn', 'GA thường có thể chuyển cảm biến bất kỳ từ tuyến dài sang tuyến ngắn, hoán đổi cảm biến giữa hai AUV và giữ nghiệm tốt để tiếp tục cải thiện. Đổi chéo hai cảm biến có thể cần hai quyết định phối hợp ở DQN, trong khi GA được cung cấp trực tiếp phép swap.'),
('Đánh giá', 'Đây là một bất lợi lớn của thiết kế hiện tại: DQN học xây lại phân công tuần tự, còn GA thực hiện các phép sửa nghiệm có định hướng. Muốn kết luận mức ảnh hưởng, cần một thí nghiệm thay đổi không gian hành động nhưng giữ các thành phần khác ổn định.'),
('4. Mạng chưa thấy rõ cấu trúc chi phí', 'Trong _get_obs(), mạng thấy phân công đã chốt, phân công GA tham chiếu, số cảm biến được giao, cảm biến tiếp theo và thời gian từng tuyến. Mạng không thấy trực tiếp ma trận chi phí, chi phí chèn cảm biến hiện tại vào từng tuyến, hoặc những cảm biến tạo thành nhóm có chi phí di chuyển thấp.'),
('Không kết luận nhầm về tính Markov', 'Với một scenario cố định, thiếu ma trận trong observation không tự động có nghĩa mất tính Markov: ma trận không đổi và phân công đủ để môi trường tính kết quả. Tuy nhiên, MLP phải học ngầm quan hệ giữa ID cảm biến và chi phí tuyến thay vì nhận các đặc trưng hỗ trợ quyết định.'),
('Khi dùng nhiều scenario', 'Nếu muốn dùng cùng mạng cho nhiều môi trường khác nhau, thiếu thông tin ma trận hoặc đặc trưng hình học còn nghiêm trọng hơn: observation cần thể hiện sự khác biệt giữa các bài toán để policy ra quyết định phù hợp.')]),
('Ngân sách và cập nhật Q', [
('5. Số episode và mức khám phá', '10.000 bước với 20 cảm biến tương đương khoảng 500 episode. Đây là số nhỏ so với không gian phân công 4^20, dù không cần duyệt hết không gian mới học được. Trong 70% đầu thời gian huấn luyện, epsilon giảm từ 1 xuống 0,05; nhiều hành động đầu phục vụ khám phá, nên chuỗi tốt và nhất quán có thể còn ít.'),
('Đối chứng chưa có cùng nền tảng tìm kiếm', 'DQN dùng genetic_assignment() với 20 cá thể × 30 thế hệ. GA thường đối chứng dùng 100 cá thể × 150 thế hệ, có khởi tạo 40/40/20 và tìm kiếm cục bộ. Không thể quy toàn bộ khoảng cách kết quả cho chất lượng Q, cũng không thể coi thế hệ và bước huấn luyện là ngân sách tương đương.'),
('Nhiều điểm xuất phát chưa được tận dụng', 'QRDQN yêu cầu top_k=5 nghiệm từ GA, nhưng sau đó chỉ sử dụng pool[0]. Năm nghiệm tốt chưa được dùng để tạo nhiều điểm xuất phát cho môi trường.'),
('6. Bootstrap kiểu DQN thông thường', 'Trong dqn_mse.py, _next_values() lấy max_a Q_target(s′, a). MSEDQN.train() ghép reward và giá trị tương lai để tạo target, rồi tối thiểu hóa MSE giữa Q hiện tại và target; có xử lý trạng thái kết thúc và hệ số discount của dữ liệu n-step. Chưa thấy lỗi dấu từ đoạn mã đã đọc.'),
('Double DQN là hướng thử, chưa phải kết luận', 'Đây chưa phải Double DQN. Lấy cực đại trên các giá trị ước lượng có thể gây đánh giá quá cao. Double DQN tách chọn hành động bằng mạng online và định giá bằng mạng target để giảm hiện tượng này. Cần đo trên dự án để biết mức ảnh hưởng thực tế.'),
('Loss và giới hạn của việc chỉnh Q', 'MSE đáng thử đối chiếu với Huber loss. Tuy nhiên, đổi loss hoặc thêm Double DQN khó bù hết hạn chế về hành động, trạng thái và ngân sách. Nhận xét về bootstrap MSEDQN không tự động là kết luận rằng QRDQN có cùng toàn bộ cơ chế cập nhật.')]),
('Thứ tự kiểm chứng và kết luận', [
('Ưu tiên 1 — đo khả năng học thực sự', 'Tách biểu đồ policy và incumbent. Đánh giá policy không khám phá trên cùng scenario; đo nó có tái tạo được nghiệm tốt hay chỉ quá trình khám phá tìm ra nghiệm đó. Có thể bổ sung phép đo Q dự đoán so với return thực tế trên các trạng thái kiểm tra.'),
('Ưu tiên 2 — chuẩn hóa phép so sánh', 'Cho các thuật toán cùng nghiệm khởi tạo, rồi đo phần cải thiện, thời gian và số lần gọi bộ đánh giá tuyến. Cùng seed không có nghĩa cùng chất lượng điểm xuất phát hoặc cùng ngân sách tính toán.'),
('Ưu tiên 3 — thử DQN cải thiện nghiệm', 'Cho hành động relocate/swap trên phân công hiện tại thay vì xây lại tuần tự. Thiết kế rõ trạng thái, điều kiện dừng và reward cho môi trường mới; đây là một thí nghiệm thay đổi mô hình bài toán, không chỉ thay một dòng mã.'),
('Ưu tiên 4 và 5 — đặc trưng rồi tham số', 'Bổ sung chi phí chèn/chuyển và tải tuyến. Sau đó thử Double DQN, reward scale, số bước và tham số học. Mỗi lần thay một yếu tố, chạy cùng tập seeds và ghi riêng chất lượng policy, incumbent cùng chi phí tính toán để xác định đóng góp.'),
('Kết luận', 'Reward hiện tại đúng mục tiêu; policy Q học chưa tốt là điều có bằng chứng từ các mốc đánh giá. Nguyên nhân ưu tiên nghi ngờ là thiết kế hành động, thông tin trạng thái và ngân sách tìm kiếm, chưa phải một lỗi trong công thức Q. Chưa có thí nghiệm loại trừ từng yếu tố để xếp hạng nguyên nhân một cách chắc chắn.'),
('Phạm vi tài liệu', 'Nhận xét từ mã và kết quả seeds 42, 43, 44 đã lưu; chưa sửa thuật toán hoặc chạy thêm huấn luyện để chứng minh quan hệ nhân quả. Phân tích và số liệu dùng mục tiêu tại tâm cảm biến, không xét xử lý bán kính truyền thông.')]),
('Nguồn đối chiếu', [
('Mã triển khai', 'Thư mục QRDQN-for-multi-AUVs-task-allocation/: makespan_rl.py (UWSNTaskAllocationEnv, _get_obs, step, build_model, GAMakespanAlgorithm); dqn_mse.py (MSETraining.train, MSEDQN._next_values); routing_makespan.py (genetic_assignment); auv_ga.py (GAAlgorithm và các phép tìm kiếm).'),
('Dữ liệu đã kiểm tra', 'result/radius_comparison_42_43_44/seed_42, seed_43, seed_44; trong mỗi thư mục ndqn hoặc qrdqn: center_strategy/training_config.json, center_strategy/best_solution.json và center_strategy/best_model/evaluations.npz. Cấu hình GA đối chứng tại result/mm_ga_tournament_42_43_44/run_config.json.'),
('Cách suy ra makespan policy từ đánh giá', 'C_policy = C_GA − R_eval × S. Chọn R_eval lớn nhất trong các mốc đã lưu tương ứng makespan policy nhỏ nhất tại các mốc ấy. Công thức dùng gamma=1, reward hiệu makespan và episode hoàn tất; không dùng incumbent làm thay thế cho policy.'),
('Tài liệu nghiên cứu', 'Hado van Hasselt, Arthur Guez, David Silver. Deep Reinforcement Learning with Double Q-learning. Bài nghiên cứu phân tích overestimation trong DQN và đề xuất Double DQN. Nguồn: https://arxiv.org/abs/1509.06461'),
('Giới hạn suy luận từ tài liệu nghiên cứu', 'Bằng chứng overestimation trong nghiên cứu gốc không chứng minh đó là nguyên nhân chủ đạo của dự án đa AUV này. Double DQN được đề xuất như một hướng thí nghiệm có cơ sở, không phải một sửa chữa bảo đảm thắng GA.'),
('Thông tin biên soạn', 'Ngày 03/12/2026. Bản PDF chuyển nội dung nhận xét trong cuộc trao đổi thành tài liệu tham khảo, giữ các phân biệt giữa bằng chứng, diễn giải và giả thuyết cần kiểm chứng.')])
]


def main():
    with PdfPages(OUT) as pdf:
        pdf.infodict().update(Title='Nhận xét DQN và nguyên nhân tối ưu kém',Subject='Phân tích code, reward, Q, policy và ngân sách tìm kiếm')
        for i,(title,sections) in enumerate(PAGES,1):
            fig=plt.figure(figsize=(8.27,11.69),facecolor='white')
            fig.text(.085,.95,'PHÂN TÍCH TRIỂN KHAI DQN / QRDQN',fontsize=9,color='#2878B5',weight='bold')
            fig.text(.085,.912,title,fontsize=20,color='#16324F',weight='bold')
            y=.855
            for heading,body in sections:
                fig.text(.085,y,heading,fontsize=11.4,weight='bold',va='top',color='#16324F')
                y-=.026
                if heading=='Bằng chứng ở seed 42, không xét bán kính':
                    ax=fig.add_axes([.085,y-.085,.83,.09])
                    ax.axis('off')
                    table=ax.table(cellText=[
                        ['GA nhỏ khởi tạo','3.023,64 s','3.023,64 s'],
                        ['Nghiệm tốt nhất từng gặp','2.862,58 s','2.862,58 s'],
                        ['Policy tốt nhất tại mốc đánh giá','3.417,30 s','3.361,82 s']],
                        colLabels=['Kết quả','GA-NDQN','GA-QRDQN'],
                        colWidths=[.55,.225,.225],cellLoc='left',bbox=[0,0,1,1])
                    table.auto_set_font_size(False)
                    table.set_fontsize(8.5)
                    for (row,col),cell in table.get_celld().items():
                        cell.set_edgecolor('#D9E2EC')
                        if row==0:
                            cell.set_facecolor('#EAF2F8')
                            cell.set_text_props(weight='bold')
                    y-=.12
                    continue
                lines=[]
                for paragraph in body.split('\n'):
                    lines.extend(textwrap.wrap(paragraph,width=90,break_long_words=False,break_on_hyphens=False))
                fig.text(.085,y,'\n'.join(lines),fontsize=10,linespacing=1.5,va='top',color='#25313C')
                y-=len(lines)*.018+.022
            if y<.07:
                raise RuntimeError(f'Overflow page {i}: {y}')
            fig.text(.085,.04,'Đa AUV • Nhận xét từ mã và thí nghiệm đã lưu',fontsize=8,color='#64748B')
            fig.text(.915,.04,f'{i} / {len(PAGES)}',fontsize=8,ha='right',color='#64748B')
            pdf.savefig(fig)
            if i==1:
                fig.savefig(ROOT/'dqn_review_preview.png',dpi=100)
            plt.close(fig)
    print(OUT)


if __name__=='__main__':
    main()
