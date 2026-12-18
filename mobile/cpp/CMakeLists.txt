cmake_minimum_required(VERSION 3.16)
project(apple_ocr_mobile_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(apple_ocr_cpp main.cpp)
target_compile_options(apple_ocr_cpp PRIVATE -O3 -Wall -Wextra)

if(APPLE)
    target_link_libraries(apple_ocr_cpp PRIVATE
        "-framework CoreFoundation"
        "-framework CoreGraphics"
        "-framework ImageIO"
    )
elseif(UNIX)
    target_link_libraries(apple_ocr_cpp PRIVATE dl pthread)
endif()
