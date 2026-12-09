const api = process.env.EDGEBENCH_API_ORIGIN ?? "http://127.0.0.1:8877";
export default {
  devIndicators: false,
  async headers() {
    return [{source:"/:path*",headers:[
      {key:"Cross-Origin-Opener-Policy",value:"same-origin"},
      {key:"Cross-Origin-Embedder-Policy",value:"require-corp"},
      {key:"Cross-Origin-Resource-Policy",value:"same-origin"},
    ]}];
  },
  async rewrites() {
    return [
      {source:"/api/data",destination:api+"/api/data"},
      {source:"/api/advice",destination:api+"/api/advice"},
      {source:"/api/site-health",destination:api+"/healthz"},
    ];
  },
};
