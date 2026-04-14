import xml.etree.ElementTree as ET
import os

# Phải khớp với tên trong thẻ <name> của file XML
classes = ["With Helmet", "Without Helmet"] 

def convert(size, box):
    dw = 1./size[0]
    dh = 1./size[1]
    x = (box[0] + box[1])/2.0
    y = (box[2] + box[3])/2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    return (x*dw, y*dh, w*dw, h*dh)

def convert_annotation(xml_path, output_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)

    with open(output_path, 'w') as out_file:
        for obj in root.iter('object'):
            cls = obj.find('name').text
            if cls not in classes:
                continue
            cls_id = classes.index(cls)
            xmlbox = obj.find('bndbox')
            b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text), 
                 float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))
            bb = convert((w, h), b) # <-- Đã sửa ở đây
            out_file.write(str(cls_id) + " " + " ".join([str(a) for a in bb]) + '\n')

# Đường dẫn (đảm bảo thư mục này tồn tại)
xml_dir = r'E:\HocKi6\DeepLearning\Helmet_Detection_YOLO\data\annotations' 
txt_out_dir = r'E:\HocKi6\DeepLearning\Helmet_Detection_YOLO\data\labels\train'

if __name__ == '__main__':
    if not os.path.exists(xml_dir):
        # Nếu lỗi đường dẫn, hãy thay bằng đường dẫn tuyệt đối E:\...
        print(f"❌ Không tìm thấy: {os.path.abspath(xml_dir)}")
    else:
        os.makedirs(txt_out_dir, exist_ok=True)
        files = [f for f in os.listdir(xml_dir) if f.endswith('.xml')]
        for xml_file in files:
            convert_annotation(os.path.join(xml_dir, xml_file), 
                               os.path.join(txt_out_dir, xml_file.replace('.xml', '.txt')))
        print(f"✅ Thành công! Đã chuyển {len(files)} file XML sang TXT.")