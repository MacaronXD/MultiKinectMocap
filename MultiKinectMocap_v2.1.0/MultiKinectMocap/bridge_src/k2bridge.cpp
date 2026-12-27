// k2bridge - thin C API over libfreenect2 for MultiKinectMocap.
// Colour frames are handed over as the untouched JPEG the sensor sends (cheap to
// record, decoded later), depth frames as uint16 millimetres (512x424).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <libfreenect2/libfreenect2.hpp>
#include <libfreenect2/frame_listener.hpp>
#include <libfreenect2/packet_pipeline.h>
#include <libfreenect2/logger.h>
#include <libfreenect2/led_settings.h>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
using namespace libfreenect2;

static const int DW = 512, DH = 424;
static int64_t now_us() {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Item {
  int type;             // 0 = colour jpeg, 1 = depth
  int64_t host_us;
  uint32_t dev_ts, seq;
  float exposure, gain;
  std::vector<uint8_t> data;
};

class Log : public Logger {
public:
  Log() { level_ = Info; }
  void log(Level level, const std::string &m) override {
    std::lock_guard<std::mutex> g(mx);
    lines.push_back(std::string(level == Error ? "[ERROR] " : level == Warning ? "[WARN] " : "[INFO] ") + m);
    if (lines.size() > 400) lines.pop_front();
  }
  std::mutex mx;
  std::deque<std::string> lines;
};

struct Device : public FrameListener {
  Freenect2Device *dev = nullptr;
  std::mutex mx;
  std::condition_variable cv;
  std::deque<std::unique_ptr<Item>> q;
  size_t q_max = 90;
  std::atomic<uint32_t> dropped{0};
  bool running = false;

  bool onNewFrame(Frame::Type type, Frame *f) override {
    if (type == Frame::Ir) return false;            // not used; caller keeps ownership
    if (f->status != 0) { dropped++; return false; }
    std::unique_ptr<Item> it(new Item);
    it->host_us = now_us();
    it->dev_ts = f->timestamp; it->seq = f->sequence;
    it->exposure = f->exposure; it->gain = f->gain;
    if (type == Frame::Color) {
      it->type = 0;
      it->data.assign(f->data, f->data + f->bytes_per_pixel);   // raw jpeg length lives here
    } else {
      it->type = 1;
      it->data.resize(DW * DH * 2);
      const float *s = reinterpret_cast<const float *>(f->data);
      uint16_t *d = reinterpret_cast<uint16_t *>(it->data.data());
      for (int i = 0; i < DW * DH; ++i) {
        float v = s[i];
        d[i] = (v > 0.f && v < 60000.f) ? (uint16_t)(v + 0.5f) : 0;   // NaN compares false -> 0
      }
    }
    {
      std::lock_guard<std::mutex> g(mx);
      if (q.size() >= q_max) { q.pop_front(); dropped++; }
      q.push_back(std::move(it));
    }
    cv.notify_one();
    return false;
  }
};

struct Ctx { std::unique_ptr<Freenect2> f2; Log *log; };
static Ctx g;

API int kb_version() { return 1; }

API int kb_init() {
  if (g.f2) return 0;
  g.log = new Log();
  setGlobalLogger(g.log);                          // libfreenect2 owns it
  g.f2.reset(new Freenect2());
  return 0;
}
// Re-enumerates and returns the number of sensors found.
API int kb_enumerate() { return g.f2 ? g.f2->enumerateDevices() : -1; }
API int kb_serial(int i, char *out, int n) {
  if (!g.f2) return -1;
  std::string s = g.f2->getDeviceSerialNumber(i);
  if (s.empty() || (int)s.size() + 1 > n) return -1;
  std::memcpy(out, s.c_str(), s.size() + 1);
  return 0;
}
// pipeline: 0 = CPU, 1 = OpenCL (GPU)
API void *kb_open(const char *serial, int pipeline, float min_m, float max_m) {
  if (!g.f2) return nullptr;
  PacketPipeline *p = nullptr;
#ifdef LIBFREENECT2_WITH_OPENCL_SUPPORT
  if (pipeline == 1) p = new OpenCLPacketPipeline(-1);
#endif
  if (!p) p = new CpuPacketPipeline();
  Freenect2Device *d = g.f2->openDevice(std::string(serial), p);
  if (!d) return nullptr;
  Device *k = new Device();
  k->dev = d;
  Freenect2Device::Config c;
  c.MinDepth = min_m; c.MaxDepth = max_m;
  c.EnableBilateralFilter = true; c.EnableEdgeAwareFilter = true;
  d->setConfiguration(c);
  d->setColorFrameListener(k);
  d->setIrAndDepthFrameListener(k);
  return k;
}
API int kb_start(void *h) {
  Device *k = (Device *)h;
  if (!k->dev->start()) return -1;
  k->running = true;
  return 0;
}
// Copies 26 colour + 9 depth parameters, in the order of the libfreenect2 structs.
API void kb_params(void *h, float *color26, float *ir9) {
  Device *k = (Device *)h;
  Freenect2Device::ColorCameraParams c = k->dev->getColorCameraParams();
  Freenect2Device::IrCameraParams i = k->dev->getIrCameraParams();
  const float cc[26] = {c.fx, c.fy, c.cx, c.cy, c.shift_d, c.shift_m,
    c.mx_x3y0, c.mx_x0y3, c.mx_x2y1, c.mx_x1y2, c.mx_x2y0, c.mx_x0y2, c.mx_x1y1, c.mx_x1y0, c.mx_x0y1, c.mx_x0y0,
    c.my_x3y0, c.my_x0y3, c.my_x2y1, c.my_x1y2, c.my_x2y0, c.my_x0y2, c.my_x1y1, c.my_x1y0, c.my_x0y1, c.my_x0y0};
  std::memcpy(color26, cc, sizeof(cc));
  const float ii[9] = {i.fx, i.fy, i.cx, i.cy, i.k1, i.k2, i.k3, i.p1, i.p2};
  std::memcpy(ir9, ii, sizeof(ii));
}
// ms <= 0 : auto exposure. Otherwise exposure is capped so the sensor keeps 30 fps indoors.
API void kb_exposure(void *h, float ms) {
  Device *k = (Device *)h;
  if (ms <= 0) k->dev->setColorAutoExposure(0);
  else k->dev->setColorSemiAutoExposure(ms);
}
// Pops one frame. Returns payload size, 0 on timeout, -2 when the buffer is too small.
API int kb_read(void *h, int timeout_ms, uint8_t *buf, int cap, int *type, int64_t *host_us,
                uint32_t *dev_ts, uint32_t *seq, float *exposure) {
  Device *k = (Device *)h;
  std::unique_ptr<Item> it;
  {
    std::unique_lock<std::mutex> l(k->mx);
    if (!k->cv.wait_for(l, std::chrono::milliseconds(timeout_ms), [k] { return !k->q.empty(); })) return 0;
    it = std::move(k->q.front());
    k->q.pop_front();
  }
  if ((int)it->data.size() > cap) return -2;
  std::memcpy(buf, it->data.data(), it->data.size());
  *type = it->type; *host_us = it->host_us; *dev_ts = it->dev_ts; *seq = it->seq; *exposure = it->exposure;
  return (int)it->data.size();
}
API uint32_t kb_dropped(void *h) { return ((Device *)h)->dropped.load(); }
API int64_t kb_now_us() { return now_us(); }
API void kb_close(void *h) {
  Device *k = (Device *)h;
  if (!k) return;
  if (k->running) k->dev->stop();
  k->dev->close();
  delete k->dev;                                   // unregisters itself and frees the GPU pipeline
  delete k;
}
API void kb_shutdown() { g.f2.reset(); }
// Drains one log line. Returns its length, 0 when there is none.
API int kb_log(char *out, int n) {
  if (!g.log || n < 2) return 0;
  std::lock_guard<std::mutex> l(g.log->mx);
  if (g.log->lines.empty()) return 0;
  std::string s = g.log->lines.front();
  g.log->lines.pop_front();
  size_t m = std::min<size_t>(s.size(), (size_t)n - 1);
  std::memcpy(out, s.data(), m); out[m] = 0;
  return (int)m;
}
