#!/usr/bin/env python3
"""
独立脚本：从 Google Cloud Storage 下载 paligemma pt_224.npz 文件

使用方法:
    python download_paligemma.py [--output OUTPUT_PATH]

示例:
    python download_paligemma.py
    python download_paligemma.py --output ./pt_224.npz
"""

import argparse
import concurrent.futures
import pathlib
import sys
import time

try:
    import fsspec
    import tqdm
except ImportError as e:
    print(f"错误: 缺少必需的依赖包。请安装: pip install fsspec[gcs] tqdm")
    print(f"详细错误: {e}")
    sys.exit(1)


def download_file(url: str, output_path: pathlib.Path, show_progress: bool = True):
    """
    从远程文件系统下载文件到本地路径。
    
    Args:
        url: 要下载的文件 URL (例如 gs://bucket/path/to/file)
        output_path: 本地保存路径
        show_progress: 是否显示下载进度条
    """
    # 确保输出目录存在
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"正在连接: {url}")
    
    # 使用 fsspec 连接到 Google Cloud Storage
    # 对于公开访问的 bucket，使用 token="anon"
    fs, path = fsspec.core.url_to_fs(url, gs={"token": "anon"})
    
    # 获取文件信息
    try:
        info = fs.info(url)
        file_size = info.get("size", 0)
        print(f"文件大小: {file_size / (1024**2):.2f} MB")
    except Exception as e:
        print(f"警告: 无法获取文件信息: {e}")
        file_size = None
    
    # 下载文件
    print(f"开始下载到: {output_path}")
    start_time = time.time()
    
    # 使用临时文件下载，然后移动到目标位置
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    
    if show_progress and file_size:
        # 使用进度条下载，通过监控文件大小来更新进度
        with tqdm.tqdm(total=file_size, unit="iB", unit_scale=True, unit_divisor=1024) as pbar:
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            future = executor.submit(fs.get, url, str(temp_path))
            
            # 监控下载进度
            while not future.done():
                if temp_path.exists():
                    try:
                        current_size = temp_path.stat().st_size
                        pbar.update(current_size - pbar.n)
                    except (OSError, FileNotFoundError):
                        pass
                time.sleep(0.5)
            
            # 等待下载完成
            future.result()
            # 确保进度条显示完成
            if temp_path.exists():
                final_size = temp_path.stat().st_size
                pbar.update(final_size - pbar.n)
    else:
        # 不使用进度条直接下载
        fs.get(url, str(temp_path))
    
    # 移动临时文件到最终位置
    if temp_path.exists():
        temp_path.rename(output_path)
    else:
        raise FileNotFoundError(f"下载失败: 临时文件不存在 {temp_path}")
    
    elapsed_time = time.time() - start_time
    
    # 验证文件已下载
    if output_path.exists():
        actual_size = output_path.stat().st_size
        print(f"✓ 下载完成!")
        print(f"  保存位置: {output_path.absolute()}")
        print(f"  文件大小: {actual_size / (1024**2):.2f} MB")
        print(f"  耗时: {elapsed_time:.2f} 秒")
        if elapsed_time > 0:
            print(f"  平均速度: {actual_size / elapsed_time / (1024**2):.2f} MB/s")
    else:
        print(f"✗ 错误: 文件下载失败，未找到输出文件")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="从 Google Cloud Storage 下载 paligemma pt_224.npz 文件",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 下载到当前目录
  python download_paligemma.py
  
  # 指定输出路径
  python download_paligemma.py --output ./models/pt_224.npz
  
  # 下载到用户主目录
  python download_paligemma.py --output ~/pt_224.npz
        """
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="./pt_224.npz",
        help="输出文件路径 (默认: ./pt_224.npz)"
    )
    
    parser.add_argument(
        "--url",
        type=str,
        default="gs://vertex-model-garden-paligemma-us/paligemma/pt_224.npz",
        help="要下载的文件 URL (默认: gs://vertex-model-garden-paligemma-us/paligemma/pt_224.npz)"
    )
    
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="不显示下载进度条"
    )
    
    args = parser.parse_args()
    
    # 解析输出路径
    output_path = pathlib.Path(args.output).expanduser().resolve()
    
    # 检查文件是否已存在
    if output_path.exists():
        response = input(f"文件已存在: {output_path}\n是否覆盖? (y/N): ")
        if response.lower() != 'y':
            print("已取消下载")
            sys.exit(0)
    
    try:
        download_file(args.url, output_path, show_progress=not args.no_progress)
    except KeyboardInterrupt:
        print("\n\n下载已取消")
        # 清理可能存在的临时文件
        temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        if temp_path.exists():
            temp_path.unlink()
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ 下载失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

