CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic
.PHONY: all test
all: gau_adaqc_wrapper orca_adaqc_wrapper

gau_adaqc_wrapper: client.c
	$(CC) $(CFLAGS) $< -o $@

orca_adaqc_wrapper: gau_adaqc_wrapper
	ln -sf gau_adaqc_wrapper $@

test: all
	python -B -m unittest -v test_interface
