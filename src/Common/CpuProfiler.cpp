#include "CpuProfiler.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <pix3.h>

#include <algorithm>
#include <cstring>

namespace
{
	uint64_t ToUnits(const FILETIME &time)
	{
		return (static_cast<uint64_t>(time.dwHighDateTime) << 32) | time.dwLowDateTime;
	}

	// Kernel + user time, in 100 ns units.
	uint64_t ProcessTime()
	{
		FILETIME creation, exit, kernel, user;
		return GetProcessTimes(GetCurrentProcess(), &creation, &exit, &kernel, &user) ? ToUnits(kernel) + ToUnits(user)
																						 : 0;
	}

	uint64_t ThreadTime(HANDLE thread)
	{
		FILETIME creation, exit, kernel, user;
		return thread && GetThreadTimes(thread, &creation, &exit, &kernel, &user) ? ToUnits(kernel) + ToUnits(user) : 0;
	}

	// The OS updates thread times at its clock tick, so usage is measured over a window long enough to hide that.
	constexpr double kUsageWindowSeconds = 0.5;
} // namespace

CpuProfiler &CpuProfiler::Get()
{
	static CpuProfiler profiler;
	return profiler;
}

CpuProfiler::CpuProfiler()
{
	usage_.logicalCores = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
	frameSamples_.reserve(kWindow);
}

bool CpuProfiler::IsMainThread() const
{
	return mainThreadId_ != 0 && GetCurrentThreadId() == mainThreadId_;
}

void CpuProfiler::BeginFrame()
{
	const Clock::time_point now = Clock::now();
	if (mainThreadId_ == 0)
	{
		mainThreadId_ = GetCurrentThreadId();
		HANDLE thread = nullptr;
		DuplicateHandle(GetCurrentProcess(),
						GetCurrentThread(),
						GetCurrentProcess(),
						&thread,
						THREAD_QUERY_LIMITED_INFORMATION,
						FALSE,
						0);
		mainThread_ = thread;
		usageStart_ = now;
		processTime_ = ProcessTime();
		mainThreadTime_ = ThreadTime(thread);
	}
	else
	{
		// Anything still open belongs to the last frame: close it there.
		while (!open_.empty())
		{
			EndScope();
		}
		AddSample(frameSamples_,
				  nextFrameSample_,
				  std::chrono::duration<float, std::milli>(now - frameStart_).count(),
				  frameStats_);
		for (Scope &scope: scopes_)
		{
			if (scope.lastFrame == frame_)
			{
				AddSample(scope.samples, scope.nextSample, static_cast<float>(scope.frameMs), scope.stats);
				scope.frameMs = 0.0;
			}
		}
		++usageFrames_;
		SampleUsage(now);
	}
	++frame_;
	frameStart_ = now;
}

void CpuProfiler::SampleUsage(Clock::time_point now)
{
	const double seconds = std::chrono::duration<double>(now - usageStart_).count();
	if (seconds < kUsageWindowSeconds)
	{
		return;
	}
	const uint64_t process = ProcessTime();
	const uint64_t mainThread = ThreadTime(static_cast<HANDLE>(mainThread_));
	// 100 ns units over seconds: x 1e-7 for seconds of CPU, x 100 for percent of a core.
	const double toPercent = 1e-5 / seconds;
	usage_.processPercent = static_cast<float>(static_cast<double>(process - processTime_) * toPercent);
	usage_.mainThreadPercent = static_cast<float>(static_cast<double>(mainThread - mainThreadTime_) * toPercent);
	usage_.mainThreadMsPerFrame =
			usageFrames_ > 0 ? static_cast<float>(static_cast<double>(mainThread - mainThreadTime_) * 1e-4 /
												  static_cast<double>(usageFrames_))
							 : 0.0f;
	usageStart_ = now;
	usageFrames_ = 0;
	processTime_ = process;
	mainThreadTime_ = mainThread;
}

void CpuProfiler::BeginScope(const char *name)
{
	PIXBeginEvent(PIX_COLOR_INDEX(static_cast<BYTE>(open_.size())), "%s", name);
	if (!IsMainThread())
	{
		return;
	}
	const uint32_t parent = open_.empty() ? kNone : open_.back().scope;
	const uint32_t scope = FindOrAddScope(parent, name);
	scopes_[scope].lastFrame = frame_;
	open_.push_back({ scope, Clock::now() });
}

void CpuProfiler::EndScope()
{
	PIXEndEvent();
	if (!IsMainThread() || open_.empty())
	{
		return;
	}
	const Open open = open_.back();
	open_.pop_back();
	scopes_[open.scope].frameMs += std::chrono::duration<double, std::milli>(Clock::now() - open.start).count();
}

uint32_t CpuProfiler::FindOrAddScope(uint32_t parent, const char *name)
{
	std::vector<uint32_t> &siblings = parent == kNone ? roots_ : scopes_[parent].children;
	for (const uint32_t index: siblings)
	{
		if (std::strcmp(scopes_[index].name.c_str(), name) == 0)
		{
			return index;
		}
	}
	const uint32_t index = static_cast<uint32_t>(scopes_.size());
	Scope scope;
	scope.name = name;
	scope.parent = parent;
	scope.depth = parent == kNone ? 0 : scopes_[parent].depth + 1;
	scope.samples.reserve(kWindow);
	scopes_.push_back(std::move(scope));
	// siblings may have moved with scopes_.
	(parent == kNone ? roots_ : scopes_[parent].children).push_back(index);
	return index;
}

void CpuProfiler::AddSample(std::vector<float> &samples, uint32_t &next, float ms, Stats &stats)
{
	if (samples.size() < kWindow)
	{
		samples.push_back(ms);
	}
	else
	{
		samples[next] = ms;
	}
	next = (next + 1) % kWindow;

	stats.lastMs = ms;
	stats.sampleCount = static_cast<uint32_t>(samples.size());
	float sum = 0.0f;
	float maximum = 0.0f;
	for (const float sample: samples)
	{
		sum += sample;
		maximum = std::max(maximum, sample);
	}
	stats.averageMs = sum / static_cast<float>(samples.size());
	stats.maxMs = maximum;
	float sorted[kWindow];
	std::copy(samples.begin(), samples.end(), sorted);
	const size_t middle = samples.size() / 2;
	std::nth_element(sorted, sorted + middle, sorted + samples.size());
	stats.medianMs = sorted[middle];
}
