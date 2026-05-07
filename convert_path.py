import sys

# 终端输入：
# python convert_path.py 路径

def convert_unc_to_linux_path(unc_path):
    """将Windows UNC路径转换为Linux格式"""
    # 移除开头的反斜杠和服务器地址
    path_part = unc_path.lstrip("\\")
    
    # 如果路径中包含服务器名（如10.16.57.94），移除它
    if "\\" in path_part:
        path_part = path_part.split("\\", 1)[1]
    
    # 替换反斜杠为正斜杠并添加/mnt/前缀
    return "/mnt/" + path_part.replace("\\", "/")

def batch_convert_paths(windows_paths):
    """批量转换Windows路径为Linux路径
    
    Args:   
        windows_paths: Windows路径列表
    Returns:
        转换后的Linux路径列表
    """
    return [convert_unc_to_linux_path(path) for path in windows_paths]

if __name__ == "__main__":
    # 在这里直接定义要转换的Windows路径列表
    windows_paths = [
r"\\10.16.57.94\dataset1\sitian\EEG_data\Data_processed"

]
    
    # 批量转换路径
    linux_paths = batch_convert_paths(windows_paths)
    
    # 打印转换结果
    print("Windows路径转Linux路径对照表：")
    print("-" * 50)
    for linux_path in linux_paths:
        print(f'"{linux_path}",')
