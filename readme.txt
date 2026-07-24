README - Miniconda Installation Guide (Vietnamese)

B.2 Hướng dẫn cài đặt Miniconda

Các bước dưới đây mô tả quy trình cài đặt Miniconda trên Windows, cung
cấp trình quản lý gói conda để thiết lập môi trường mô phỏng.

1.  Truy cập https://www.anaconda.com/download, đăng ký tài khoản
    Anaconda, chọn Windows 64-bit Graphical Installer trong mục
    Miniconda.
2.  Mở thư mục Downloads và chạy trình cài đặt. Không chạy từ Favorites.
    Nếu lỗi, tạm tắt antivirus. Nếu đã cài All Users, gỡ và cài lại Just
    Me.
3.  Đọc EULA và nhấn I Agree.
4.  Chọn:

-   Just Me (khuyến nghị)
-   All Users (cần quyền Administrator)

5.  Nhấn Next.
6.  Chọn thư mục cài đặt (không có khoảng trắng hoặc ký tự đặc biệt),
    nhấn Next.
7.  Tùy chọn:

-   Create shortcuts
-   Add Miniconda3 to PATH (không khuyến nghị)
-   Register Miniconda3 as my default Python 3.13 (mặc định)
-   Clear the package cache upon completion

8.  Nhấn Install.
9.  Nhấn Next hai lần rồi Finish.

Kiểm tra cài đặt

Mở Anaconda Prompt.

(base) C:>

Chạy:

    conda list

Nếu hiện danh sách package thì cài đặt thành công.

Cài đặt Python

    conda create --name reinforcement python=3.11

Nhấn y/Enter để đồng ý.

Kích hoạt môi trường:

    conda activate reinforcement

Cài đặt package

    conda activate reinforcement

    pip install numpy gymnasium stable-baselines3 elkai pandas matplotlib sb3-contrib
