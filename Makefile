# 1. Compiler and Flags
CC = gcc-16
# -Iinclude tells the compiler to look in the include/ folder for .h files
CFLAGS = -Wall -Wextra -Iinclude -g -O3 -fopenmp

# 2. Directories
SRC_DIR = src
INC_DIR = include
OBJ_DIR = obj
BIN_DIR = bin

# 3. Files
# Find all .c files in the src/ directory
SRCS = $(wildcard $(SRC_DIR)/*.c)
# Create a list of .o files in the obj/ directory based on the .c files
OBJS = $(patsubst $(SRC_DIR)/%.c, $(OBJ_DIR)/%.o, $(SRCS))

# 4. Target executable name
TARGET = $(BIN_DIR)/main

# 5. Rules

# Default rule when you just type 'make'
all: $(TARGET)

# Rule to link the object files into the final executable
$(TARGET): $(OBJS)
	@mkdir -p $(BIN_DIR)
	$(CC) $(CFLAGS) -o $@ $^

# Rule to compile .c files into .o files
$(OBJ_DIR)/%.o: $(SRC_DIR)/%.c
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

# Clean rule to remove compiled files (run 'make clean')
clean:
	rm -rf $(OBJ_DIR) $(BIN_DIR)

# Tell make these aren't real files
.PHONY: all clean
