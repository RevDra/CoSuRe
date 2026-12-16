"""
**Tên dự án đề xuất:** **PortGuard AI – Hệ thống Thị giác Máy tính Đa luồng Giám sát Container và Báo cáo Tự động tại Cảng vụ**

---

### 1. Bối cảnh và Lý do hình thành ý tưởng (Problem Statement)

Tại các cảng biển và trung tâm logistics hiện đại, cổng kiểm soát ra vào (Gate-in / Gate-out) và khu vực bãi chứa là những điểm nút giao thông quan trọng nhất. Hiện nay, quy trình kiểm tra tình trạng vỏ container và đối chiếu mã hiệu phần lớn vẫn phụ thuộc vào nhân sự kiểm đếm trực tiếp (tallyman) hoặc hệ thống chụp ảnh tĩnh truyền thống:

* **Hạn chế về tốc độ và độ chính xác:** Dưới áp lực giải phóng hàng nhanh, việc quan sát bằng mắt thường dễ bỏ sót các vết hư hại nhỏ ở góc khuất (như nóc container hoặc mặt bên trên cao), dẫn đến tranh chấp trách nhiệm pháp lý giữa hãng tàu, đơn vị vận tải và cảng vụ sau khi hàng rời bãi.
* **Rủi ro an toàn lao động:** Nhân viên phải di chuyển gần luồng xe đầu kéo trọng tải lớn để ghi nhận mã số ISO và chụp ảnh tình trạng vỏ công, tiềm ẩn nguy cơ tai nạn cao và chịu ảnh hưởng lớn bởi điều kiện thời tiết (mưa lớn, ban đêm).
* **Độ trễ trong xử lý sự cố và báo cáo:** Dữ liệu kiểm tra thủ công thường được nhập liệu rời rạc, thiếu tính đồng bộ thời gian thực. Khi phát hiện container hư hại nặng (thủng vách, biến dạng khung chịu lực, hỏng hệ thống làm lạnh), người phụ trách thường nhận thông tin chậm, làm gián đoạn kế hoạch xếp dỡ và điều phối bãi.

**Giải pháp đề xuất:** Xây dựng **PortGuard AI** – hệ thống giám sát thông minh ứng dụng Thị giác Máy tính (Computer Vision) kết hợp xử lý đa luồng camera thời gian thực. Hệ thống tự động nhận diện, phân loại container, đọc mã định danh, phát hiện vị trí cùng mức độ hư hại trên bề mặt, đồng thời xuất báo cáo và cảnh báo tức thì đến người phụ trách. Để tối ưu thời gian phát triển và kiểm thử toàn diện các kịch bản sự cố hiếm gặp, hệ thống được triển khai và kiểm chứng trên môi trường mô phỏng 3D có tính vật lý và ánh sáng sát thực tế.

---

### 2. Mục tiêu của dự án

1. **Tự động hóa giám sát đa góc nhìn:** Vận hành đồng thời tối thiểu 4 luồng camera thời gian thực bao quát toàn bộ các mặt quan trọng của container (mặt trái, mặt phải, nóc và cửa sau) khi phương tiện di chuyển qua cổng kiểm soát.
2. **Nhận diện và định danh chính xác:** Tự động phân loại chủng loại container (20ft, 40ft, container lạnh reefer, container bồn tank...) và trích xuất mã số định danh theo chuẩn quốc tế ISO 6346.
3. **Đánh giá hư hại đa chiều:** Phát hiện các dạng hư hại phổ biến (móp méo, thủng/rách, gỉ sét nặng, bong tróc sơn diện rộng), xác định chính xác vùng mặt bị ảnh hưởng và phân cấp mức độ nghiêm trọng để hỗ trợ ra quyết định điều phối.
4. **Tự động hóa quy trình báo cáo:** Tổng hợp dữ liệu từ 4 camera thành một hồ sơ điện tử thống nhất cho từng lượt xe và gửi báo cáo tự động kèm hình ảnh bằng chứng khoanh vùng lỗi tới người quản lý qua các kênh liên lạc tức thì.
5. **Chứng minh tính khả thi qua mô phỏng 3D:** Xây dựng kịch bản vận hành cổng cảng 3D hoàn chỉnh để kiểm thử độ ổn định, tốc độ xử lý thời gian thực và khả năng phản ứng của hệ thống trước nhiều tình huống giả lập khác nhau.

---

### 3. Phạm vi và Kiến trúc tổng thể của hệ thống

Hệ thống được thiết kế theo kiến trúc xử lý luồng dữ liệu phân tầng, đảm bảo tính tách biệt giữa môi trường tạo dữ liệu (mô phỏng 3D) và lõi xử lý trí tuệ nhân tạo. Nhờ đó, khi chuyển sang triển khai thực tế tại cảng, hệ thống chỉ cần thay thế nguồn đầu vào từ camera ảo sang camera IP công nghiệp mà không cần thay đổi kiến trúc lõi.

#### Tầng 1: Môi trường Mô phỏng Cảng vụ 3D (Digital Twin Simulation)

* **Không gian mô phỏng:** Tái hiện khu vực cổng kiểm soát thông minh (Smart Gate) tại cảng biển với làn xe đầu kéo, khung giàn treo camera, hệ thống đèn chiếu sáng và các điều kiện môi trường linh hoạt (ban ngày, chiều tối, sương mù nhẹ).
* **Hệ thống 4 Camera thời gian thực:**
* *Camera 1 (Left Side View):* Đặt ngang tầm thân xe bên trái, chuyên trách quét toàn bộ vách trái và mã số bên hông.
* *Camera 2 (Right Side View):* Đặt đối xứng bên phải, quét vách phải và phát hiện biến dạng dọc thân.
* *Camera 3 (Top-Down View):* Đặt trên đỉnh giàn cổng hướng thẳng xuống, khắc phục điểm mù lớn nhất của con người là phần nóc container (nơi thường bị đọng nước, gỉ sét hoặc thủng do va chạm cần cẩu).
* *Camera 4 (Rear Gate View):* Đặt góc chéo phía sau cổng, ghi nhận mặt cửa sau, bản lề, thanh khóa, kẹp chì (seal) và mã số in trên cửa.
* **Bộ dữ liệu mô hình 3D đa dạng:** Bao gồm các mẫu container nguyên vẹn và các biến thể hư hại được thiết kế chi tiết về hình khối lẫn chất liệu bề mặt (vết lõm vật lý, vết rách xuyên thấu, mảng ăn mòn rỉ sét) để kiểm tra khả năng phản hồi của AI.

#### Tầng 2: Lõi Xử lý Thị giác Máy tính Đa luồng (Multi-Stream AI Engine)

* **Phát hiện và Theo dõi đối tượng (Detection & Multi-Camera Tracking):** Nhận diện khung bao container theo thời gian thực trên cả 4 luồng hình ảnh. Thuật toán theo dõi đa đối tượng giúp bám sát chuyển động của container từ lúc tiến vào vùng quét cho đến khi rời khỏi cổng, đảm bảo mỗi lượt xe chỉ được ghi nhận một lần duy nhất.
* **Phân loại chủng loại (Container Classification):** Phân biệt kích thước tiêu chuẩn (20 feet, 40 feet, 45 feet) và đặc tính kỹ thuật (container khô thường, container lạnh có cụm máy nén phía trước, container bồn).
* **Nhận diện ký tự quang học (OCR chuẩn ISO 6346):** Trích xuất chuỗi ký tự định danh gồm 4 chữ cái mã chủ sở hữu, 6 chữ số sê-ri và 1 chữ số kiểm tra (Check Digit). Hệ thống tích hợp thuật toán kiểm tra toán học theo chuẩn ISO 6346 để tự động loại bỏ các khung hình bị mờ hoặc đọc sai ký tự, chỉ chốt mã số khi đạt độ tin cậy cao.
* **Phát hiện và Phân vùng hư hại (Damage Detection & Segmentation):**
* *Xác định vị trí:* Ánh xạ trực tiếp từ góc nhìn camera (Mặt trái, Mặt phải, Nóc, Cửa sau) kết hợp chia lưới tọa độ tương đối (Phần đầu, Phần giữa, Phần đuôi) trên từng mặt để chỉ rõ vị trí lỗi.
* *Đánh giá mức độ nghiêm trọng:* Sử dụng mô hình phân đoạn vùng ảnh (Instance Segmentation) để tính toán tỷ lệ diện tích hư hại và loại hình tổn thương, từ đó phân loại thành 3 cấp độ nghiệp vụ:
* **Mức 1 – Bình thường / Nhẹ (Low):** Vỏ nguyên vẹn hoặc chỉ trầy xước sơn nhẹ, gỉ sét bề mặt diện tích nhỏ, không ảnh hưởng kết cấu và khả năng chống nước. Cho phép lưu thông bình thường.
* **Mức 2 – Trung bình (Medium):** Móp méo cục bộ kích thước vừa, bong tróc sơn diện rộng hoặc gỉ sét ăn sâu tại một vùng. Hệ thống ghi nhận vào hồ sơ lưu trữ để đối chiếu trách nhiệm và đề xuất bảo dưỡng định kỳ.
* **Mức 3 – Nghiêm trọng (Critical):** Thủng vách, rách nóc, cong vênh khung chịu lực chính, hỏng bản lề cửa hoặc biến dạng nặng. Kích hoạt cảnh báo khẩn cấp để yêu cầu dừng xe, cách ly container khỏi luồng xếp dỡ lên tàu.
#### Tầng 3: Bộ tổng hợp Dữ liệu & Động cơ Quy tắc (Aggregator & Rule Engine)

* **Đồng bộ hóa đa nguồn:** Liên kết kết quả phân tích từ cả 4 luồng camera dựa trên dấu thời gian (timestamp) và mã số container được nhận diện chung giữa các góc quay.
* **Chấm điểm rủi ro tổng hợp:** Nếu một container có nhiều vết hư hại ở các mặt khác nhau, bộ quy tắc sẽ tổng hợp và lấy mức độ nghiêm trọng cao nhất làm trạng thái quyết định của toàn bộ container.

#### Tầng 4: Giao diện Giám sát và Báo cáo Tự động (Dashboard & Automated Reporting)

* **Bảng điều khiển trung tâm (Real-time Dashboard):** Hiển thị trực quan đồng thời 4 luồng video có phủ lớp đồ họa AI (khung nhận diện, vùng khoanh đỏ vết hư hại, nhãn phân loại và mã số OCR). Kèm theo bảng nhật ký (log) cập nhật tức thì từng lượt xe qua cổng.
* **Hệ thống gửi báo cáo tự động:** Ngay khi container rời khỏi vùng kiểm soát, hệ thống tự động đóng gói một bản báo cáo hoàn chỉnh gồm: Mã số container, Chủng loại, Thời gian qua cổng, Bảng tổng hợp vị trí & mức độ hư hại, kèm theo ảnh chụp cận cảnh các vị trí lỗi đã được AI khoanh vùng. Báo cáo này được đẩy tự động qua Webhook tới ứng dụng nhắn tin công việc (Telegram, Microsoft Teams hoặc Email) của trưởng ca cảng vụ.

---

### 4. Điểm nổi bật và Tính ứng dụng thực tiễn

* **Giải quyết bài toán điểm mù toàn diện:** Việc kết hợp 4 góc camera bao gồm cả góc nhìn từ trên cao giúp phát hiện triệt để các hư hại trên nóc container – nguyên nhân hàng đầu gây thấm nước làm hỏng hàng hóa bên trong nhưng thường bị bỏ qua khi kiểm tra thủ công.
* **Tối ưu hóa hiệu năng xử lý thời gian thực:** Áp dụng cơ chế kích hoạt thông minh theo vùng quan tâm (ROI Trigger) và tối ưu hóa mô hình suy luận (ONNX / TensorRT), cho phép hệ thống xử lý mượt mà 4 luồng video đồng thời mà không đòi hỏi hạ tầng máy chủ quá đắt đỏ.
* **Tính sẵn sàng chuyển giao cao (Sim-to-Real Ready):** Kiến trúc phần mềm được đóng gói theo chuẩn mô-đun. Bản demo 3D không chỉ đóng vai trò minh họa ý tưởng mà còn là công cụ tạo dữ liệu tổng hợp (Synthetic Data) giá trị, giúp huấn luyện mô hình AI trước khi tinh chỉnh (fine-tune) trên dữ liệu camera thực tế tại các cảng biển Việt Nam.
* **Minh bạch hóa dữ liệu quản lý:** Mọi lượt kiểm tra đều có bằng chứng hình ảnh gắn nhãn thời gian và kết quả đánh giá khách quan, giúp giảm thiểu thời gian thông quan tại cổng cảng và hạn chế tối đa tranh chấp thương mại giữa các bên liên quan.

---

### 5. Kế hoạch triển khai bản Demo trong khuôn khổ dự án

1. **Giai đoạn 1 – Xây dựng kịch bản và Môi trường 3D:** Thiết kế làn cổng kiểm soát trong engine 3D (Unity/Unreal Engine), bố trí 4 camera theo chuẩn góc quét thực tế và tạo bộ mẫu container đại diện cho 3 trạng thái: Nguyên vẹn, Hư hại trung bình và Hư hại nghiêm trọng. Thiết lập giao thức truyền luồng video thời gian thực sang hệ thống xử lý.
2. **Giai đoạn 2 – Huấn luyện và Tích hợp lõi AI:** Thu thập và gán nhãn dữ liệu từ môi trường mô phỏng, huấn luyện mô hình nhận diện đối tượng, phân vùng vết hư hại và tích hợp bộ đọc mã ISO 6346. Tối ưu tốc độ chạy song song 4 luồng.
3. **Giai đoạn 3 – Phát triển Dashboard và Kênh báo cáo tự động:** Xây dựng giao diện giám sát trực quan, kết nối cơ sở dữ liệu lưu trữ lịch sử và lập trình bot gửi báo cáo tự động kèm hình ảnh bằng chứng qua Telegram/Email ngay khi phát hiện container qua cổng.
4. **Giai đoạn 4 – Kiểm thử toàn trình và Hoàn thiện:** Chạy thử nghiệm liên tục kịch bản đoàn xe nhiều container nối đuôi nhau với các tình huống lỗi xen kẽ để đo lường độ trễ, tỷ lệ nhận diện đúng và tinh chỉnh ngưỡng cảnh báo trước khi trình bày dự án.
"""