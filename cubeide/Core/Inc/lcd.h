/* USER CODE BEGIN Header */
/**
 ******************************************************************************
 * @file           : lcd.h
 * @brief          : LCD driver header file
 ******************************************************************************
 * @attention
 *
 * Copyright (c) 2025 STMicroelectronics.
 * All rights reserved.
 *
 * This software is licensed under terms that can be found in the LICENSE file
 * in the root directory of this software component.
 * If no LICENSE file comes with this software, it is provided AS-IS.
 *
 ******************************************************************************
 */
/* USER CODE END Header */

#ifndef __LCD_H
#define __LCD_H

#ifdef __cplusplus
extern "C" {
#endif

/* Includes ------------------------------------------------------------------*/
#include <stdint.h>
#include "stm32h7xx_hal.h"

// LCD颜色定义 (16位RGB565格式)
#define RED 0xF800
#define GREEN 0x07E0
#define BLUE 0x001F
#define WHITE 0xFFFF
#define BLACK 0x0000
#define YELLOW 0xFFE0
#define CYAN 0x07FF      // 青色 (Green + Blue)
#define GRAY0 0xEF7D     // 灰色0
#define GRAY1 0x8410     // 灰色1
#define GRAY2 0x4208     // 灰色2
#define DARK_BLUE 0x0010 // 深蓝色，用作背景

/* USER CODE BEGIN PD */
#define LCD_CS_PIN GPIO_PIN_12 // PB12
#define LCD_CS_PORT GPIOB
#define LCD_RST_PIN GPIO_PIN_14 // PB14
#define LCD_RST_PORT GPIOB
#define LCD_DC_PIN GPIO_PIN_1 // PB1
#define LCD_DC_PORT GPIOB
#define LCD_BLK_PIN GPIO_PIN_0 // PB0
#define LCD_BLK_PORT GPIOB

// Software SPI pins
#define LCD_SCK_PIN GPIO_PIN_13 // PB13
#define LCD_SCK_PORT GPIOB
#define LCD_MOSI_PIN GPIO_PIN_15 // PB15
#define LCD_MOSI_PORT GPIOB
/* USER CODE END PD */

extern SPI_HandleTypeDef hspi2;

// 基础LCD函数
void LCD_Reset(void);
void LCD_WriteCommand(uint8_t cmd);
void LCD_WriteData(uint8_t data);
void LCD_Init(void);
void LCD_SetAddrWindow(uint16_t x0, uint16_t y0, uint16_t x1, uint16_t y1);
void LCD_Clear(uint16_t color);
void LCD_FillRect(uint16_t x, uint16_t y, uint16_t w, uint16_t h, uint16_t color);

// 绘图函数
void LCD_DrawPixel(uint16_t x, uint16_t y, uint16_t color);
void Gui_DrawPoint(uint16_t x, uint16_t y, uint16_t color);

// 文字显示函数
void LCD_DrawNumber(uint16_t x, uint16_t y, uint32_t number, uint16_t color, uint16_t bg_color);
void LCD_DrawChar(uint16_t x, uint16_t y, char ch, uint16_t color, uint16_t bg_color);
void LCD_DrawString(uint16_t x, uint16_t y, const char *str, uint16_t color, uint16_t bg_color);

// 测试函数
void LCD_TestFont(uint32_t current_time);

// 绘制16x16数据矩阵为格子并标注指定传感器值
// matrix: 指向256个压力值（按 row*16 + col 排列）
// screen_w/screen_h: 屏幕显示区域，建议传入 240/180
// max_value: 用于归一化颜色映射的最大压力值（例如 4095 或 1023）
void LCD_DrawGridFromMatrix(const uint16_t* matrix, uint16_t screen_w, uint16_t screen_h, uint16_t max_value);

// 在给定的传感器索引位置绘制并显示数值（用于输出12个压力值）
// sensor_indices: 指向传感器索引数组（0-255），n_sensors: 个数
void LCD_DisplaySensorValues(const uint16_t* matrix, const uint16_t* sensor_indices, int n_sensors, uint16_t screen_w, uint16_t screen_h);

// 按列优先（column-major）排列绘制 16x16 网格并高亮指定索引
// matrix: 指向256个压力值（索引按 0..255，对应 column*16 + row）
// highlight_indices: 需要高亮的索引数组（0..255）
// n_highlight: 高亮数量
// color: 高亮颜色（RGB565）
void LCD_DrawGridColumnMajorHighlight(const uint16_t* matrix, const uint16_t* highlight_indices, int n_highlight, uint16_t screen_w, uint16_t screen_h, uint16_t max_value, uint16_t highlight_color);

// 示例调用：使用你给的 12 个点绘制并显示数值（内部用默认 240x180）
void LCD_DrawSampleGrid12(const uint16_t* matrix, const uint16_t* sensor_indices, int n_sensors);

// 测试/示例入口：在 lcd.c 中封装的样例绘制（构造测试矩阵并绘制高亮12点）
void LCD_DoSampleDraw12(void);

// 将 0..max_value 的数值映射到 蓝色 -> 深红 渐变，并按列优先填充 16x16 格子
// values: 指向 256 个 uint32 值（列优先：idx = col*16 + row）
// max_value: 映射的上限（例如 50000）；小于等于 0 时使用 50000
// screen_w/screen_h: 绘制区域大小（例如 240,180）
void LCD_FillMatrixValuesColumnMajor(const uint32_t* values, uint32_t max_value, uint16_t screen_w, uint16_t screen_h);

// 只更新指定索引的格子（按列优先：index = col*16 + row），values[i] 对应 indices[i]
// indices 的值范围 [0..255]，按 column-major 格式表示格子位置
void LCD_UpdateCellsFromValues(const uint32_t* values, const uint16_t* indices, int n_indices, uint32_t max_value, uint16_t screen_w, uint16_t screen_h);

#ifdef __cplusplus
}
#endif

#endif /* __LCD_H */