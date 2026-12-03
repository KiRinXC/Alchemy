"""严格识别 Lab02 目录迁移前保存的训练配置。"""

PATH = "lab/02_buffer/parameter_buffer/compat.py"

# 两个训练入口只调整目录、导入和恢复流程；配置随目录原样移动。
# 每项保留迁移前后的完整指纹，任意其他源码变化继续由原比较拒绝。
MIGRATED = (
    (
        "lab/02_buffer/train.py",
        "9a90ccd5d5190dd1e50f92ddfe82deb5c8f240f70cb0ef2b9e34aaecf8992324",
        "lab/02_buffer/parameter_buffer/train.py",
        "39aa0b2e3f5b02013435f932d87578a4b02081a666b81baa55137d3a9c36760f",
    ),
    (
        "lab/02_buffer/config.toml",
        "949ec8a410cc758fbe9cd43f9b9a842be6fccc69cfa5190d140d6af8189358be",
        "lab/02_buffer/parameter_buffer/config.toml",
        "949ec8a410cc758fbe9cd43f9b9a842be6fccc69cfa5190d140d6af8189358be",
    ),
    (
        "lab/02_buffer/nonbn_bn/train.py",
        "6aa62f34499f92ec2190eb4ba39b85578fe35bc20c12c9fbe88ec55285f7b791",
        "lab/02_buffer/nonbn_bn/train.py",
        "d416b207c804b7cc3187b1bf3f0a20b7fed106febe794a3f63d1baae5dfd136b",
    ),
)


def check_configuration(saved, current):
    """先核对现行配置，再尝试将当前完整指纹投影到历史路径。"""
    if saved == current:
        return
    code = current["code_sha256"].copy()
    del code[PATH]
    message = "配置、实现或输入与已有进度不一致。"
    for old_path, old_sha, new_path, new_sha in MIGRATED:
        if new_path not in code:
            continue
        if code.pop(new_path) != new_sha:
            raise ValueError(message)
        code[old_path] = old_sha
    if saved != {**current, "code_sha256": code}:
        raise ValueError(message)
