/*
 *  SMART CUDA 0.3: films. Records a page, or your own pictures, as .mp4 (also .mov, .mkv, .webm and .gif).
 *
 *      smartFilm film("heat.mp4", 1280, 720);  // 30 pictures for each second of the film
 *      for (int frame = 0; frame < 300; frame++) { compute(); film.add(page); }
 *      film.finish();                          // or at the end of the scope
 *
 *  Needs the program ffmpeg. How long the computer needs for a picture does not matter: the film always runs evenly.
 *
 *  Copyright (c) 2013-2026 Mark Amo-Boateng. MIT License, see LICENSE.
 */

#pragma once

#include "smartPage.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#ifndef _WIN32
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <signal.h>
#include <time.h>
#endif

SMART_BEGIN

class smartFilm
{
	std::string path;
	smartSize w, h;
	double rate;
	FILE *pipe = NULL;
	long long count = 0;
	bool ended = false;
	std::vector<uchar4> pixels;

	static bool endsWith(const std::string &s, const char *end) { const size_t n = strlen(end); return s.size() >= n && s.compare(s.size() - n, n, end) == 0; }
	static std::string quoted(const std::string &s)
	{
#ifdef _WIN32
		if (s.find_first_of("\"%") != std::string::npos) smartFail("a film cannot be called %s", s.c_str());
		return "\"" + s + "\"";
#else
		std::string q = "'";
		for (char c : s) { if (c == '\'') q += "'\\''"; else q += c; }
		return q + "'";
#endif
	}
#if !defined(_WIN32) && !defined(__APPLE__)
	// if ffmpeg stops, a write is an error here, and not the end of the program. only for this thread, and only during the write.
	// what the program does with SIGPIPE stays, and signals that are not from this write still arrive
	class NoPipeSignal
	{
		sigset_t pipe, before;
		bool waiting; // was there one already? it is not ours
		static void mask(int how, const sigset_t *set, sigset_t *old)
		{
#ifdef __linux__
			sigprocmask(how, set, old); // also only this thread, and it needs no -pthread with an older glibc
#else
			pthread_sigmask(how, set, old);
#endif
		}
	public:
		bool broken = false; // did the write fail with EPIPE? only then there is a signal of ours
		NoPipeSignal()
		{
			sigemptyset(&pipe);
			sigaddset(&pipe, SIGPIPE);
			mask(SIG_BLOCK, &pipe, &before);
			sigset_t now;
			sigemptyset(&now);
			sigpending(&now);
			waiting = sigismember(&now, SIGPIPE) == 1;
		}
		~NoPipeSignal()
		{
			const timespec none = {0, 0};
			if (broken && !waiting) while (sigtimedwait(&pipe, NULL, &none) < 0 && errno == EINTR) {}
			mask(SIG_SETMASK, &before, NULL);
		}
		NoPipeSignal(const NoPipeSignal &) = delete;
		NoPipeSignal &operator=(const NoPipeSignal &) = delete;
	};
#endif
	void open()
	{
#ifdef _WIN32
		if (system("ffmpeg -version > NUL 2>&1") != 0) smartFail("films need the program ffmpeg. get it from ffmpeg.org, and add it to the PATH");
#else
		if (system("ffmpeg -version > /dev/null 2>&1") != 0) smartFail("films need the program ffmpeg, for example with: sudo apt install ffmpeg");
#endif
		char in[200];
		snprintf(in, sizeof(in), "ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgba -s %lldx%lld -r %.6g -i - ", (long long)w, (long long)h, rate);
		std::string how;
		if (!endsWith(path, ".gif")) how = "-pix_fmt yuv420p -vf \"pad=ceil(iw/2)*2:ceil(ih/2)*2\" "; // most players need this, and even sizes
		if (endsWith(path, ".mp4") || endsWith(path, ".mov") || endsWith(path, ".mkv")) how += "-crf 18 "; // sharp text
		const std::string command = in + how + quoted("file:" + path);
#ifdef _WIN32
		pipe = _popen(command.c_str(), "wb");
#else
		pipe = popen(command.c_str(), "w");
#endif
		if (pipe == NULL) smartFail("ffmpeg could not be started");
		bool ready = setvbuf(pipe, NULL, _IONBF, 0) == 0; // whole pictures are written anyway. so close() has nothing left to write
#ifdef __APPLE__
		ready = ready && fcntl(fileno(pipe), F_SETNOSIGPIPE, 1) != -1; // if ffmpeg stops, a write is an error, and not the end of the program
#endif
		if (!ready) { ended = true; close(); smartFail("the connection to ffmpeg could not be prepared"); }
	}
	int close()
	{
		FILE *p = pipe;
		pipe = NULL;
#ifdef _WIN32
		return _pclose(p);
#else
		return pclose(p);
#endif
	}
	void write()
	{
		if (ended) smartFail("%s is finished. make another smartFilm", path.c_str());
		if (pipe == NULL) open();
		bool good;
		{
#if !defined(_WIN32) && !defined(__APPLE__)
			NoPipeSignal quiet; // after open(), because ffmpeg would keep it
#endif
			good = fwrite(pixels.data(), sizeof(uchar4), pixels.size(), pipe) == pixels.size();
#if !defined(_WIN32) && !defined(__APPLE__)
			quiet.broken = !good && errno == EPIPE;
#endif
		}
		if (!good) { ended = true; close(); smartFail("ffmpeg could not write %s. its message is above", path.c_str()); }
		count++;
	}

public:
	explicit smartFilm(const std::string &_path, smartSize _w = 1280, smartSize _h = 720, double picturesPerSecond = 30) : path(_path), w(_w), h(_h), rate(picturesPerSecond)
	{
		smartDetail::checkSize(w, h);
		if (!(rate > 0 && rate <= 1000)) smartFail("a film has up to 1000 pictures in a second, not %g", rate);
	}
	smartFilm(const smartFilm &) = delete;
	smartFilm &operator=(const smartFilm &) = delete;
	~smartFilm() { try { finish(); } catch (const std::exception &e) { fprintf(stderr, "%s\n", e.what()); } }

	// the next picture of the film
	void add(smartPage &page) { add(page.drawFrame(w, h, 1 / rate)); }
	template <int location> void add(const smartMemory<uchar4, location> &picture)
	{
		if (picture.sizeX() != w || picture.sizeY() != h || picture.size() != w * h) smartFail("this film has pictures of %lld x %lld, not %lld x %lld", (long long)w, (long long)h, (long long)picture.sizeX(), (long long)picture.sizeY());
		pixels.resize((size_t)(w * h));
		smartBorrow(pixels) = picture;
		write();
	}
	// writes the end of the file
	void finish()
	{
		ended = true;
		if (pipe == NULL) return;
		if (close() != 0) smartFail("ffmpeg could not write %s. its message is above", path.c_str());
	}
	long long size() const { return count; }           // pictures until now
	double seconds() const { return count / rate; }    // how long the film is
};

SMART_END
