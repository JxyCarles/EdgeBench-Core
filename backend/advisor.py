"""Explain one measured kernel and its mathematical Roofline bound."""
def run_id(row):
    return f'{row["tensor"]}|{row["m"]}|{row["threads"]}|{row["kernel"]}'

def explain(data, selected):
    match=lambda r:run_id(r)==selected
    run=next((r for r in data["kernels"]["runs"] if match(r)),None)
    point=next((r for r in data["roofline"]["points"] if match(r)),None)
    if run is None or point is None:
        raise KeyError(selected)
    ceiling=next(row for row in data["roofline"]["ceilings"] if row["threads"]==run["threads"])
    intensity=point["arithmetic_intensity_estimate"]
    bw=ceiling["stream_gb_s"]*intensity
    peak=ceiling["fma_gflops"]
    bound=min(bw,peak) if peak is not None else bw
    scenario=("估算的带宽上界较低。可先对照权重布局、压缩减少的字节和拆包开销。"
              if peak is None or bw<peak else "估算的计算上界较低。可先对照向量化、分块和线程利用率。")
    return {"run_id":selected,"kernel":run["kernel"],"median_ms":run["median_ms"],
            "estimated_intensity":intensity,"roof_bound_gflops":bound,
            "measured_equivalent_gflops":point["equivalent_gflops"],
            "summary":scenario+" 这里使用理论最少张量字节，实际瓶颈仍需性能计数器佐证。","source":"roofline.json + kernels.json"}
