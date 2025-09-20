import cv2
import numpy as np
import os
import shutil

def apply_auto_notch_filter(gray_image, steps_folder):
    """
    Hàm chuyên dụng để loại bỏ nhiễu sóng tuần hoàn.
    Tự động tìm điểm nhiễu.
    """
    dft = cv2.dft(np.float32(gray_image), flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)
    
    magnitude_spectrum = 20 * np.log(cv2.magnitude(dft_shift[:,:,0], dft_shift[:,:,1]) + 1)
    cv2.imwrite(os.path.join(steps_folder, "2a_frequency_spectrum.png"), cv2.normalize(magnitude_spectrum, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U))

    rows, cols = gray_image.shape
    crow, ccol = rows // 2 , cols // 2
    
    center_row = magnitude_spectrum[crow, :]
    center_row[ccol-5:ccol+5] = 0 
    
    max_idx = np.argmax(center_row)
    sym_idx = cols - max_idx
    
    print(f"    -> Tự động phát hiện nhiễu tại cột: {max_idx} và {sym_idx}")

    mask = np.ones((rows, cols), np.uint8) * 255
    radius = 12
    cv2.circle(mask, (max_idx, crow), radius, 0, -1)
    cv2.circle(mask, (sym_idx, crow), radius, 0, -1)
    
    cv2.imwrite(os.path.join(steps_folder, "2b_auto_notch_mask.png"), mask)
    
    mask_float = mask / 255.0
    final_mask = cv2.merge([mask_float, mask_float])

    fshift_filtered = dft_shift * final_mask

    f_ishift = np.fft.ifftshift(fshift_filtered)
    img_back = cv2.idft(f_ishift)
    img_back = cv2.magnitude(img_back[:,:,0], img_back[:,:,1])
    
    filtered_image = cv2.normalize(img_back, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    
    return filtered_image

def process_and_count(input_path, output_name):
    steps_folder = os.path.join("processing_steps", output_name)
    os.makedirs(steps_folder, exist_ok=True)

    original_image = cv2.imread(input_path)
    cv2.imwrite(os.path.join(steps_folder, "0_original.png"), original_image)
    
    gray_for_visualization = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
    
    if 'wavy_noise' in output_name:
        print(f"-> Áp dụng LỌC NOTCH TỰ ĐỘNG (FFT)...")
        gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
        gray_for_visualization = gray.copy()
        cv2.imwrite(os.path.join(steps_folder, "1_grayscale.png"), gray)
        
        # Bước 1: Lọc nhiễu sóng bằng FFT
        filtered_image = apply_auto_notch_filter(gray, steps_folder)
        cv2.imwrite(os.path.join(steps_folder, "3_notch_filtered.png"), filtered_image)
        
        # *** BƯỚC SỬA LỖI QUAN TRỌNG NHẤT ***
        # Ảnh sau FFT thường chứa nhiễu rác li ti. Lọc trung vị là giải pháp hoàn hảo.
        print("    -> Khử nhiễu rác sau FFT bằng Lọc Trung vị...")
        denoised_after_fft = cv2.medianBlur(filtered_image, 5) # Kernel 5x5
        cv2.imwrite(os.path.join(steps_folder, "4_median_denoised_after_fft.png"), denoised_after_fft)
        
        # Bước 3: Phân ngưỡng trên ảnh đã được làm sạch hoàn toàn
        _, binary_image = cv2.threshold(denoised_after_fft, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Các quy trình khác giữ nguyên
    elif 'gradient' in output_name or 'color_noise' in output_name:
        if 'color_noise' in output_name:
            print("-> Áp dụng khử nhiễu màu + Top-hat...")
            processed_img = cv2.medianBlur(original_image, 3)
            gray = cv2.cvtColor(processed_img, cv2.COLOR_BGR2GRAY)
        else:
            print("-> Áp dụng Top-hat cho nền dốc...")
            gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
        
        gray_for_visualization = gray.copy()
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        _, binary_image = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    elif 'segmented' in output_name:
        print("-> Áp dụng quy trình đơn giản cho ảnh đã phân đoạn...")
        gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
        gray_for_visualization = gray.copy()
        _, binary_image = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    
    cv2.imwrite(os.path.join(steps_folder, "final_binary.png"), binary_image)
    
    # Các bước cuối: Dọn dẹp và đếm
    kernel_morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned_image = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel_morph, iterations=1)
    
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(cleaned_image, connectivity=8)
    
    output_visual = cv2.cvtColor(gray_for_visualization, cv2.COLOR_GRAY2BGR)
    final_count = 0
    min_area = 50
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            final_count += 1
            x, y, w, h = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            cv2.rectangle(output_visual, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    cv2.putText(output_visual, f"So luong: {final_count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    final_path = os.path.join("final_results", f"{output_name}_counted.png")
    cv2.imwrite(final_path, output_visual)

    return final_count

# ==================== MAIN SCRIPT ====================
if __name__ == "__main__":
    if os.path.exists("final_results"): shutil.rmtree("final_results")
    if os.path.exists("processing_steps"): shutil.rmtree("processing_steps")
    os.makedirs("final_results")
    os.makedirs("processing_steps")
    
    input_folder = "input_images"
    if not os.path.isdir(input_folder):
        print(f"Lỗi: Thư mục '{input_folder}' không tồn tại.")
        exit()

    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not image_files:
        print(f"Lỗi: Không tìm thấy file ảnh nào trong thư mục '{input_folder}'.")
        exit()

    print("--- Bắt đầu xử lý với quy trình FFT + Median Blur hoàn chỉnh ---")
    results = {}
    for filename in sorted(image_files):
        input_path = os.path.join(input_folder, filename)
        output_name = os.path.splitext(filename)[0]
        
        print(f"\nĐang xử lý: {filename}...")
        count = process_and_count(input_path, output_name)
        results[filename] = count
        print(f"==> Kết quả cho '{filename}': Đếm được {count} hạt gạo.")

    print("\n\n--- TỔNG KẾT KẾT QUẢ ---")
    print("="*45)
    print(f"{'Tên file':<30} | {'Số lượng đếm được'}")
    print("-"*45)
    for filename, count in results.items():
        print(f"{filename:<30} | {count}")
    print("="*45)
    print("\nHoàn tất!")