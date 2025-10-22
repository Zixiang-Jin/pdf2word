import requests
import pdfplumber
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import io
import time
import cv2
import numpy as np

# 设置DeepSeek API密钥
DEEPSEEK_API_KEY = 'sk-wkabqmnrtsqixgvnmbbytrudyujzhmtebxdwugkzxidxwocj'

# 1. 提取PDF文本内容
def extract_text_from_pdf(pdf_path):
    try:
        with pdfplumber.open(pdf_path) as pdf:
            text_by_page = []  # 存储每一页的文本内容
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_by_page.append(page_text.strip())  # 每页内容作为一个元素
            return text_by_page
    except Exception as e:
        print(f"提取PDF文本失败: {e}")
        return []

# 2. 提取PDF中的图片
def extract_images_from_pdf(pdf_path):
    images = []
    try:
        doc = fitz.open(pdf_path)
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            image_list = page.get_images(full=True)
            for img_index, img in enumerate(image_list):
                xref = img[0]
                base_image = doc.extract_image(xref)
                images.append(base_image["image"])
        doc.close()
    except Exception as e:
        print(f"提取图片失败: {e}")
    return images

# 3. OCR识别图片中的文本
def ocr_image(image_data):
    try:
        image = Image.open(io.BytesIO(image_data))
        
        # 转为灰度图
        image = image.convert('L')
        
        # 图像二值化增强OCR识别
        image_np = np.array(image)  # 将PIL图像转换为numpy数组
        _, image_bin = cv2.threshold(image_np, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # 使用Tesseract进行OCR识别
        text = pytesseract.image_to_string(image_bin, lang='chi_sim+eng')  # 中英文识别
        
        return text.strip()
    except Exception as e:
        print(f"OCR识别失败: {e}")
        return ""

# 4. 合并PDF文本和OCR内容
def extract_and_process(pdf_path):
    text_by_page = extract_text_from_pdf(pdf_path)
    
    # 如果文本提取效果不好，再使用OCR
    if not text_by_page or len(text_by_page) < 1:
        print("文本提取较少，尝试OCR识别...")
        images = extract_images_from_pdf(pdf_path)
        ocr_text_by_page = []
        for i, img in enumerate(images):
            print(f"处理图片 {i+1}/{len(images)}")
            ocr_text = ocr_image(img)
            ocr_text_by_page.append(ocr_text)
        return ocr_text_by_page
    else:
        return text_by_page

# 5. 不再按字符数，而是按页数分块
def slice_text_by_page(text_by_page):
    return text_by_page  # 返回的是按页分的内容

# 6. 调用DeepSeek API扩展内容
def expand_with_deepseek(content, prompt):
    url = "https://api.siliconflow.cn/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json"
    }
    data = {
        "model": "Qwen/QwQ-32B",  # 这里的模型是根据API文档设置的
        "messages": [
            {
                "role": "user", 
                "content": f"{prompt}\n\n{content}"
            }
        ],
        "max_tokens": 2000,  # 可以根据需求调整
        "temperature": 0.7,
        "stream": False
    }
    
    try:
        response = requests.post(url, json=data, headers=headers, timeout=60)
        if response.status_code == 200:
            result = response.json()
            return result['choices'][0]['message']['content']
        else:
            print(f"API错误: {response.status_code}, {response.text}")
            return ""
    except Exception as e:
        print(f"API调用失败: {e}")
        return ""

# 7. 保存内容到文件
def save_to_file(content, filename="expanded_course_script01.txt"):
    with open(filename, 'a', encoding='utf-8') as f:
        f.write(content + "\n" + "="*50 + "\n\n")

# 8. 主函数
def process_pdf_and_generate_script(pdf_path, prompt):
    print("开始提取PDF内容...")
    combined_text_by_page = extract_and_process(pdf_path)
    
    if not combined_text_by_page:
        print("未能提取到有效文本内容")
        return
    
    print(f"提取到总页数: {len(combined_text_by_page)} 页")
    
    # 按页切分文本
    pages = slice_text_by_page(combined_text_by_page)
    
    print(f"共切分为 {len(pages)} 页进行处理")
    
    for i, page_content in enumerate(pages, start=1):
        print(f"处理第 {i}/{len(pages)} 页...")
        
        if len(page_content.strip()) < 50:  # 跳过过短的文本块
            continue
            
        expanded_content = expand_with_deepseek(page_content, prompt)
        
        if expanded_content:
            print(f"第 {i} 页扩展完成，长度: {len(expanded_content)}")
            save_to_file(f"页 {i} 扩展结果:\n{expanded_content}")
        
        # 添加延迟避免API限制
        time.sleep(1)

# 使用示例
if __name__ == "__main__":
    pdf_path = r"D:\\杂七杂八\\研究生文件\\实验室项目\\老师分享\\《数字人-现代物流管理》\\现代物流管理课件\\第1章 物流概论.pdf"  # 替换为你的PDF路径
    try:
        with open('001.txt', 'r', encoding='utf-8') as file:
            prompt = file.read()
    except FileNotFoundError:
        print("文件 '001.txt' 未找到，请确认文件路径正确。")
        exit()  # 退出程序
    except Exception as e:
        print(f"读取文件时发生错误: {e}")
        exit()  # 退出程序
    
    process_pdf_and_generate_script(pdf_path, prompt)
