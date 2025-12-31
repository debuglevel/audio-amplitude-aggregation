from typing import Any

import numpy
import pandas
import matplotlib.pyplot
import os
import psutil
import soundfile

# Should stay 60 if we want to analyze only a few hours.
# 3600 might be useful though if audio is multiple days.
BUCKET_SIZE_SECONDS = 60

def print_memory_usage():
    process = psutil.Process(os.getpid())
    print(f"Memory (MB) used by this Python process: {process.memory_info().rss / 1024 / 1024} MB")


def get_amplitude(audio, chunk_start: int, chunk_size: int, sample_rate) -> tuple[float, float]:
    chunk_end = min(chunk_start + chunk_size, len(audio))
    audio_chunk = audio[chunk_start:chunk_end]
    time_chunk = numpy.arange(chunk_start, chunk_end) / sample_rate

    # Convert this chunk to a data frame
    audio_data_chunk = pandas.DataFrame({
        'time': time_chunk,
        'amplitude': audio_chunk
    })

    # Change the amplitude to a positive value
    audio_data_chunk['amplitude'] = audio_data_chunk['amplitude'].abs()

    # Add up all the amplitudes in this chunk
    summarized_amplitudes = audio_data_chunk['amplitude'].sum()

    time_bucket = (time_chunk.min() / 60)
    return time_bucket, summarized_amplitudes


def process_audio(filename):
    print_memory_usage()
    print("Loading audio file...")
    audio, sample_rate = soundfile.read(filename)
    print_memory_usage()

    chunk_size = sample_rate * BUCKET_SIZE_SECONDS

    amplitudes = pandas.DataFrame(columns=['time_bucket', 'amplitude'])

    for chunk_start in range(0, len(audio), chunk_size):
        time_bucket, summarized_amplitudes = get_amplitude(audio, chunk_start, chunk_size, sample_rate)

        # Add the time and the aggregated amplitude to the aggregated data
        amplitudes = pandas.concat([amplitudes, pandas.DataFrame({
            'time_bucket': [time_bucket],
            'amplitude': [summarized_amplitudes]
        })], ignore_index=True)

    print(f"Aggregated data is {len(amplitudes)} rows long.")

    print(f"Plotting aggregated data...")
    matplotlib.pyplot.plot(amplitudes['time_bucket'], amplitudes['amplitude'])
    matplotlib.pyplot.xticks(ticks=numpy.arange(0, amplitudes['time_bucket'].max(), 10))
    matplotlib.pyplot.xlabel("time (minutes)")
    matplotlib.pyplot.ylabel("amplitude")
    matplotlib.pyplot.title("aggregated audio data")
    matplotlib.pyplot.show()


def main():
    process_audio("Silvester 2024.flac")
    # process_audio("Silvester 2025.flac")


if __name__ == "__main__":
    main()
