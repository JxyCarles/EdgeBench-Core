import "./styles.css";
export const metadata = {
  title: "EdgeBench Core · 内核实验台",
  description: "浏览器 WASM 与同源 CPU 性能证据",
};
export default function Layout({children}) {
  return <html lang="zh-CN"><body>{children}</body></html>;
}
