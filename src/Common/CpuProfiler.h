#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

// CPU timing for the main thread, the CPU-side counterpart of the GPU profile scopes.
//
// Named scopes nest. Each one is timed on the main thread, summed over the frame (a scope that runs twice in a frame
// counts once, with both times added) and kept as a rolling window of per-frame totals. Every scope, on any thread,
// is also a PIX CPU event, so a PIX timing capture shows them on the thread timelines. Scopes on other threads are PIX
// events only.
//
// The profiler also samples the process's and the main thread's CPU time from the OS, which counts what the scopes
// cannot: the driver's, Streamline's and the texture loader's threads, and time the main thread spends blocked.
//
// Per frame: BeginFrame() once at the top of the main loop, then scopes, with CPU_SCOPE or Begin/EndScope.
class CpuProfiler
{
public:
	struct Stats
	{
		float lastMs = 0.0f;
		float averageMs = 0.0f;
		float medianMs = 0.0f;
		float maxMs = 0.0f;
		uint32_t sampleCount = 0;
	};

	struct Scope
	{
		std::string name;
		uint32_t parent = kNone;
		uint32_t depth = 0;
		std::vector<uint32_t> children; // in the order they first ran
		Stats stats;
		uint64_t lastFrame = 0; // the last frame it ran in
		// This frame's total so far, and the window of past totals.
		double frameMs = 0.0;
		std::vector<float> samples;
		uint32_t nextSample = 0;
	};

	// What the OS counts, over the last half second or so.
	struct Usage
	{
		// 100 is one core kept busy. The process counts every thread; the main thread counts only time it ran, not
		// time it waited.
		float processPercent = 0.0f;
		float mainThreadPercent = 0.0f;
		float mainThreadMsPerFrame = 0.0f;
		uint32_t logicalCores = 0;
	};

	static constexpr uint32_t kNone = ~0u;

	static CpuProfiler &Get();

	CpuProfiler(const CpuProfiler &) = delete;
	CpuProfiler &operator=(const CpuProfiler &) = delete;

	// Closes the last frame, and makes the calling thread the one whose scopes are timed.
	void BeginFrame();

	// name must outlive the scope. Scopes must close in the reverse of the order they opened.
	void BeginScope(const char *name);
	void EndScope();

	// Every scope seen so far; the roots are those with parent kNone. Scopes that have not run for a while (a pass
	// that is off, a rebuild) keep their last stats: IsRecent says whether to show them.
	const std::vector<Scope> &GetScopes() const
	{
		return scopes_;
	}

	bool IsRecent(const Scope &scope) const
	{
		return frame_ - scope.lastFrame <= kWindow;
	}

	// The main loop's frame, BeginFrame to BeginFrame.
	const Stats &GetFrameStats() const
	{
		return frameStats_;
	}

	const Usage &GetUsage() const
	{
		return usage_;
	}

private:
	CpuProfiler();

	static constexpr uint32_t kWindow = 64;

	using Clock = std::chrono::steady_clock;

	struct Open
	{
		uint32_t scope;
		Clock::time_point start;
	};

	bool IsMainThread() const;
	uint32_t FindOrAddScope(uint32_t parent, const char *name);
	static void AddSample(std::vector<float> &samples, uint32_t &next, float ms, Stats &stats);
	void SampleUsage(Clock::time_point now);

	std::vector<Scope> scopes_;
	std::vector<uint32_t> roots_;
	std::vector<Open> open_;
	uint64_t frame_ = 0;
	uint32_t mainThreadId_ = 0;
	void *mainThread_ = nullptr; // a real handle to the main thread, for its CPU times

	Clock::time_point frameStart_;
	Stats frameStats_;
	std::vector<float> frameSamples_;
	uint32_t nextFrameSample_ = 0;

	Usage usage_;
	Clock::time_point usageStart_;
	uint64_t usageFrames_ = 0;
	uint64_t processTime_ = 0; // 100 ns units, kernel + user, at usageStart_
	uint64_t mainThreadTime_ = 0;
	uint32_t usageSamples_ = 0;
};

// Times the enclosing block.
class CpuScope
{
public:
	explicit CpuScope(const char *name)
	{
		CpuProfiler::Get().BeginScope(name);
	}

	~CpuScope()
	{
		CpuProfiler::Get().EndScope();
	}

	CpuScope(const CpuScope &) = delete;
	CpuScope &operator=(const CpuScope &) = delete;
};

#define CPU_SCOPE_CONCAT_(a, b) a##b
#define CPU_SCOPE_CONCAT(a, b) CPU_SCOPE_CONCAT_(a, b)
#define CPU_SCOPE(name) CpuScope CPU_SCOPE_CONCAT(cpuScope_, __LINE__)(name)
