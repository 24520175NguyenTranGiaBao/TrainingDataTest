# Đề xuất đề tài nghiên cứu
## Phân tích các nguồn nghiên cứu về dự báo điện năng hiện tại
1. Sử dụng các mô hình Deep Learning như LSTM hay Transformer.
- Dùng số lượng lớn dữ liệu để mô hình học.
2. Nhóm Transfer Learning 
- Lấy mô hình từ nhà này gắn sang nhà khác và điều chỉnh cho phù hợp.
3. Nhóm Meta Learning
- Huấn luyện mô hình trên hàng nghìn kịch bản khác nhau để nó bắt được nhịp chỉ sau vài ngày dữ liệu.
4. Nhóm phân cụm (Clustering)
- Chia các hộ gia đình thành các nhóm nhỏ hơn để mô hình học hiệu quả với từng đặc điểm sinh hoạt của từng hộ gia đình.
- Ví dụ như: Nhóm đi làm cả ngày, nhóm ở nhà nội trợ, nhóm dùng điện kinh doanh....

> Các phương pháp truyền thống đang nhiều người làm nên khó tìm research gap, nhóm em tập trung vào những xu hướng mới hiện tại: Meta learning cho bài toán few-short.
## Xác định research gap hiện tại
- Hiện nay đã có bài nghiên cứu chứng minh được sự hiệu quả của Meta-learning đối với dữ liệu ít.
- Bài báo liên quan về meta-learning không phân cụm: https://www.mdpi.com/1996-1073/18/3/742. Đề cập các bất lợi của việc phân cụm như: số lượng cụm lớn sẽ gây tốn kém tài nguyên, việc phân cụm khiến mô hình không tận dụng được các đặc điểm chung tồn tại giữa các cụm khác nhau. Đề xuất một thuật toán mới không cần phân cụm và vẫn đạt hiệu quả cao.
- Bài báo liên quan về phân cụm cho Meta-learning: https://www.sciencedirect.com/science/article/abs/pii/S0378779625000719. Tuy nhiên bài báo này chỉ cho thấy phân cụm giúp tăng độ chính xác cho Meta-learning chứ chưa giải thích được cụ thể sự phân cụm tác động như thế nào đến cách học.
- Tuy nhiên chưa có bài NCKH nào phân tích sự tác động của phân cụm (clustering) lên Meta-learning về mặt số liệu mà chỉ suy luận:
  - Liệu việc phân cụm làm cho Meta-learning học tốt hơn hay bị hạn chế hơn.
  - Việc phân cụm tác động cụ thể như thế nào đối với meta-learning

## Xác định câu hỏi nghiên cứu
- RQ1: Việc chia nhóm (clustering) các kiểu dùng điện (như ngày thường, ngày lễ, hay mùa hè, mùa đông) có thực sự giúp dự báo chính xác hơn khi chúng ta chỉ có trong tay vài ngày dữ liệu hay không?
- RQ2: Phương thức tích hợp clustering vào Meta-learning nào sẽ mang lại hiệu năng và độ ổn định tốt hơn: Buộc nó phải học chuyên biệt cho từng nhóm một (Task-specific), hay cho nó học chung tất cả nhưng dạy nó cách tự nhận diện "nhãn" đặc trưng của mỗi nhóm (Embedding)?.
- RQ3: Chúng ta có thể chứng minh một cách rõ ràng tại sao mỗi nhóm thói quen lại bị ảnh hưởng bởi các yếu tố khác nhau không? (Ví dụ: Tại sao với nhóm này thì nhiệt độ là then chốt, nhưng với nhóm kia thì lịch sinh hoạt mới là yếu tố quyết định?)

## Xác định đóng góp
- **Meta-learning framework**: Cho phép mô hình "học cách học" và thích ứng nhanh với các chế độ tải điện khác nhau với ít mẫu dữ liệu.
- **Cluster-guided task construction**: Gom nhóm các ngày có đặc điểm giống nhau (ví dụ: nhóm "Ngày hè nắng nóng", nhóm "Ngày lễ nghỉ ngơi") rồi mới cho mô hình học từng nhóm đó.
- **Explainable AI (XAI) hai tầng**:
  - Tầng 1 - Giải thích cụm: Trả lời câu hỏi "Tại sao ngày này lại được xếp vào nhóm ngày lễ?" (Ví dụ: Vì đó là ngày nghỉ và mức dùng điện thấp đột ngột) .
  - Tầng 2 - Giải thích dự báo: Trả lời câu hỏi "Tại sao dự báo hôm nay dùng nhiều điện thế?" (Ví dụ: Vì SHAP chỉ ra rằng nhiệt độ hôm nay tăng cao dẫn đến dùng điều hòa nhiều).

## Hướng triển khai
### Pipeline tổng quan
Preprocessing -> Regime Clustering -> Task Construction -> Meta-learning (MAML) -> Few-shot Evaluation -> XAI.
### Dữ liệu và tiền sử lý
- Dataset dự định:
  - ISO-NE (2010-2023, ~120k mẫu) 
  - GEFCom2017.
- Việc sử lý dữ liệu sẽ được nhóm xây dựng sau

### Phân loại bối cảnh (Regime Clustering)
- Chia ra 2 hướng để làm:
  - Daily Profile Vector Approach
  - Learned Embedding + DTW Clustering
**1. Daily Profile Vector Approach**
- Cách tiếp cận này tập trung vào hình dáng của biểu đồ phụ tải.
- Daily Profile Vector: Mỗi ngày trích xuất ra một vector 24 chiều (tương ứng với 24 giờ trong ngày).
- Normalization (Chuẩn hóa).
- K-Means (k=4-8): Thuật toán sẽ tự động gom các ngày có hình dáng biểu đồ giống nhau vào chung một nhóm.
- Kết quả mong đợi:
  - Ngày thường mùa hè: Đỉnh cao vào trưa và chiều tối (do dùng điều hòa).
  - Ngày lễ/Cuối tuần: Mức dùng điện thấp và dàn trải hơn.
  - Sự kiện cực đoan: Những ngày bão hoặc nắng nóng kỷ lục có hình dáng biến động mạnh.

2. Learned Embedding + DTW Clustering
- Xử lý những trường hợp mà cách A bỏ lỡ.
- Learned Embedding: Thay vì dùng trực tiếp 24 con số của 24 giờ thì ta dùng một mạng thần kinh để "nén" dữ liệu đó thành một chuỗi mã hóa thông minh hơn (embedding). Nó giúp bắt được các quy luật ẩn mà mắt thường hoặc phép toán cộng trừ đơn giản không thấy được.
- DTW (Dynamic Time Warping):
  - So sánh: K-Means thông thường sẽ so sánh 1h sáng hôm nay với 1h sáng hôm qua. Nhưng nếu hôm nay mọi người dậy muộn hơn 15 phút thì sao? K-Means sẽ thấy chúng "khác nhau".
  - DTW: Nó có khả năng "co giãn" thời gian để nhận ra rằng hai biểu đồ thực chất là một, chỉ là bị lệch đi một chút về mặt thời gian.
  
> Làm cả 2 hướng sau đó so sánh để kiểm chứng xem phương pháp biểu diễn clustering nào thực sự mang lại hiệu quả tốt hơn cho Meta-learning (trả lời Câu hỏi nghiên cứu RQ2 về phương thức tích hợp nào mang lại hiệu năng tốt hơn). Ngoài ra, kết quả từ việc phân cụm (dù là A hay B) sẽ là đầu vào để xây dựng các task cho thuật toán MAML, giúp mô hình học nhanh hơn.

### Huấn luyện Meta-learning
- Xây dựng các bài tập dựa trên nhóm bối cảnh và dạy mô hình cách thích ứng nhanh với từng tình huống khác nhau.
- Chọn LSTM (Long Short-Term Memory) làm mô hình cốt lõi để dự báo, các thông số cụ thể của mô hình nhóm sẽ quyết định sau.
- Dùng thuật toán MAML để dạy mô hình.
- Dạy theo 2 chiến lược:
  - **Cluster-guided Sampling:** Học theo chuyên đề, ví dụ khi dạy mô hình về "Ngày lễ" thì chỉ đưa dữ liệu ngày lễ vào một bài tập cụ thể. Giúp mô hình tập trung cao độ vào đặc điểm của từng nhóm bối cảnh vật lý
  - **Cluster-ID Embedding:** Đưa mọi dữ liệu vào nhưng dán nhãn cho mô hình nhận biết được từng chuyên đề. Mô hình sẽ tự học cách phân biệt các nhãn này mà không cần phải chia bài tập thủ công.

> So sánh 2 chiến lược sẽ trả lời được RQ2.

### Baselines 
- So sánh với nhóm mô hình truyền thống(STM (vanilla), BiLSTM, XGBoost, Transformer) để chứng tỏ hiệu quả tốt hơn khi dùng meta learning.
- So sánh với nhóm sau đây để chứng minh giá trị của phân cụm:
  - MAML (không cluster): Nếu kết quả tốt hơn mô hình này thì chứng minh được vai trò của việc phân cụm (RQ1)
  - Per-cluster models: xem liệu việc Học cách học (Meta-learning) có thực sự hiệu quả hơn việc chỉ đơn thuần chia nhỏ dữ liệu ra để học hay không.

## Giải thích mô hình (XAI)
### Giải thích cụm
- Centroid Visualization (Vẽ biểu đồ 24h): Vẽ ra hình dáng tiêu thụ điện điển hình của từng cụm. Ví dụ: Cụm 1 có hình dáng biểu đồ vọt lên vào buổi tối (thói quen sinh hoạt), trong khi Cụm 2 lại bằng phẳng hơn (khu công nghiệp).
- Cluster Statistics (Thống kê thực tế): Chỉ ra các đặc điểm hữu hình như nhiệt độ trung bình cao hơn ở cụm mùa hè hoặc tỷ lệ ngày nghỉ cao ở cụm ngày lễ.
- Rule Extraction (Cây quyết định mô phỏng): Dùng các quy tắc logic đơn giản để mô tả cụm. Ví dụ "Nếu Nhiệt độ > 30°C và là Thứ Bảy thì thuộc Cụm 3".

### Giải thích dự báo
- SHAP (Global & Per-cluster): Giúp xếp hạng tầm quan trọng của các yếu tố (features).
  - Global: Nhìn chung yếu tố nào quan trọng nhất (ví dụ: dữ liệu quá khứ).
  - Per-cluster: Ở cụm Mùa hè, nhiệt độ là quan trọng nhất, nhưng ở cụm Ngày lễ, lịch nghỉ mới là yếu tố quyết định.
- LIME (Case studies): Tập trung giải thích cho một ngày cụ thể, đặc biệt là các ngày có dự báo bất thường. Giúp người vận hành biết: "Riêng ngày hôm nay, dự báo cao là do sự kiện X vừa xảy ra"

## Tính mới và đóng góp
- Dạy học theo ngữ cảnh thực tế: Gom các ngày có đặc tính giống nhau thành một chuyên đề riêng để dạy mô hình.
- **XAI: Giải thích lý do clustering hiệu quả (hoặc không) thông qua XAI hai tầng.**