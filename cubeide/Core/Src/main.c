/* USER CODE BEGIN Header */
/**
 ******************************************************************************
 * @file           : main.c
 * @brief          : Main program body - Clean USB Host CDC
 ******************************************************************************
 */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */
#include "lcd.h"
#include "usb_host.h"
#include "usbh_cdc.h"
#include "usbh_core.h"
#include "usb_bt_forwarder.h"
#include "usb_host.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdarg.h>
#include <stdlib.h>
#include "posture_model.h"

// LCD尺寸定义
#define LCD_WIDTH  240
#define LCD_HEIGHT 240

/* USER CODE END Includes */

/* Private function prototypes -----------------------------------------------*/
/* USER CODE BEGIN PFP */

// --- Phase 1: 显示队列操作函数 ---
static uint8_t enqueue_text_cmd(uint16_t x, uint16_t y, const char* text, 
                                uint16_t color, uint16_t bg_color);
static uint8_t enqueue_number_cmd(uint16_t x, uint16_t y, uint32_t number, 
                                  uint16_t color, uint16_t bg_color);
static uint8_t enqueue_clear_cmd(uint16_t color);
static void process_display_queue(void);

// --- Phase 3: 双缓冲操作函数 ---
static void double_buffer_init(void);
static void swap_buffers(void);
static void flush_back_buffer_to_lcd(void);

// --- Phase 2: 显示任务函数 ---
static void display_timer_init(void);
void display_task_handler(void);

/* USER CODE END PFP */

/* Private variables ---------------------------------------------------------*/
SPI_HandleTypeDef hspi2;
UART_HandleTypeDef huart2;

/* USER CODE BEGIN PV */
// DMA传输状态标志 - LCD需要
volatile uint8_t dma_transfer_complete = 1;

// LCD尺寸定义
#define LCD_WIDTH  240
#define LCD_HEIGHT 240

// --- Phase 1: 显示队列系统 ---
typedef enum {
    DISPLAY_CMD_TEXT,
    DISPLAY_CMD_NUMBER,
    DISPLAY_CMD_CLEAR
} display_cmd_type_t;

typedef struct {
    display_cmd_type_t type;
    uint16_t x, y;
    uint16_t color, bg_color;
    char text[32];
    uint32_t number;
} display_cmd_t;

#define DISPLAY_QUEUE_SIZE 16
static display_cmd_t display_queue[DISPLAY_QUEUE_SIZE];
static uint8_t queue_head = 0, queue_tail = 0;
static uint8_t display_need_refresh = 0;

// --- Phase 3: 双缓冲系统 ---
#define LCD_BUFFER_SIZE (LCD_WIDTH * LCD_HEIGHT * 2)  // 16位色深
static uint16_t lcd_buffer_1[LCD_BUFFER_SIZE / 2];     // 缓冲区1
static uint16_t lcd_buffer_2[LCD_BUFFER_SIZE / 2];     // 缓冲区2
static uint8_t front_buffer_is_1 = 1;                 // 前台缓冲区选择标志
static uint8_t buffer_swap_pending = 0;               // 缓冲区交换标志
static uint8_t use_double_buffer = 1;                 // 双缓冲启用标志

// 获取前台和后台缓冲区指针的宏
#define FRONT_BUFFER() (front_buffer_is_1 ? lcd_buffer_1 : lcd_buffer_2)
#define BACK_BUFFER()  (front_buffer_is_1 ? lcd_buffer_2 : lcd_buffer_1)

// --- Phase 2: 定时器中断显示刷新 ---
static volatile uint8_t display_timer_flag = 0;
static uint32_t display_frame_count = 0;
static const uint16_t TARGET_FPS = 25;           // 目标帧率 25 FPS
static const uint16_t FRAME_INTERVAL_MS = 1000 / TARGET_FPS;  // 40ms间隔

// CDC数据缓冲区
uint8_t CDC_RX_Buffer[256];  // 优化：从512减少到256

// UART发送缓冲区 - 避免在USB中断中直接调用UART函数
#define UART_TX_BUF_SIZE 512
uint8_t uart_tx_buffer[UART_TX_BUF_SIZE];
volatile uint32_t uart_tx_head = 0;
volatile uint32_t uart_tx_tail = 0;
static uint8_t uart_tx_busy = 0;
static uint32_t uart_tx_sending_len = 0;  // 记录当前发送的长度

// USB Host相关变量
extern USBH_HandleTypeDef hUsbHostFS;
extern ApplicationTypeDef Appli_state;

// --- CDC 流处理 (环形缓冲, 在 callback 写入, 主循环解析) ---
#define CDC_STREAM_BUF_SIZE 512
uint8_t cdc_stream_buf[CDC_STREAM_BUF_SIZE];
volatile uint32_t cdc_stream_head = 0; // 写指针
volatile uint32_t cdc_stream_tail = 0; // 读指针
volatile uint8_t cdc_data_available = 0; // 表示有新数据

// 额外诊断变量
volatile uint32_t last_line_time_ms = 0; // 上次成功解析行的时间戳 (ms)

// --- 优化：最新完整帧缓存 ---
#define FRAME_MAX_LEN 256
static char latest_frame[FRAME_MAX_LEN];
static volatile uint8_t frame_ready = 0;

// 调试标志
uint8_t debug_enabled = 1; // 改为全局变量，以便其他文件访问

// 坐姿预测相关变量
static int current_posture = 1; // 默认normal
static uint32_t prediction_count = 0; // 识别次数
static uint8_t prediction_in_progress = 0; // 预测进行中标志

// 数据接收统计
static uint32_t data_receive_count = 0; // 接收的数据条数

// 保存上次的传感器数据（用于无新数据时继续检测）
static uint32_t last_sensor_values[12] = {0};
static uint8_t last_sensor_valid = 0;
static uint32_t last_sensor_time = 0;
#define SENSOR_TIMEOUT_MS 2000  // 2秒无数据超时

// 坐姿预测显示函数 - 优化版本，不显示传感器值，只显示统计信息
static int last_displayed_posture = -1;
static uint32_t last_displayed_prediction_count = 0;
static uint32_t last_displayed_receive_count = 0;
static uint8_t display_initialized = 0;

// --- 震动器和LED警报系统 ---
#define ALERT_WINDOW_MS 5000         // 5秒监控窗口
#define ALERT_THRESHOLD 0.90f        // 90%阈值
#define RECOVERY_DELAY_MS 2000       // 2秒恢复延迟
#define MIN_SAMPLES 5                // 最少5个样本

// 姿态统计结构
typedef struct {
    uint32_t left_count;
    uint32_t right_count;
    uint32_t normal_count;
    uint32_t total_count;
    uint32_t window_start_time;
} posture_stats_t;

static posture_stats_t posture_stats = {0};
static uint8_t alert_active = 0;
static uint32_t continuous_normal_start = 0;

/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
static void MPU_Config(void);
static void MX_GPIO_Init(void);
static void MX_SPI2_Init(void);
static void MX_USART2_UART_Init(void);
void MX_USB_HOST_Init(void);
void MX_USB_HOST_Process(void);

/* USER CODE BEGIN PFP */
// 蓝牙调试输出函数
void bluetooth_printf(const char *format, ...) {
    char buffer[256]; // 优化：从512减少到256
    va_list args;
    va_start(args, format);
    int len = vsnprintf(buffer, sizeof(buffer) - 2, format, args); // 留2字节给\r\n

    va_end(args);
    
    if (len > 0) {
        // 确保不会溢出
        if (len > sizeof(buffer) - 3) len = sizeof(buffer) - 3;
        
        // 添加换行
        buffer[len] = '\r';
        buffer[len + 1] = '\n';
        buffer[len + 2] = '\0';
        
        // 放入UART发送缓冲区
        for (int i = 0; i < len + 2; i++) {
            uint32_t next = (uart_tx_head + 1) % UART_TX_BUF_SIZE;
            if (next != uart_tx_tail) {
                uart_tx_buffer[uart_tx_head] = buffer[i];
                uart_tx_head = next;
            } else {
                break; // 缓冲区满
            }
        }
    }
}

// --- 优化：快速解析USB流，只保留最后一个完整帧 ---
void fast_parse_usb_stream(void) {
    static char line[FRAME_MAX_LEN];
    static uint16_t pos = 0;
    
    while (cdc_stream_tail != cdc_stream_head) {
        uint8_t c = cdc_stream_buf[cdc_stream_tail];
        cdc_stream_tail = (cdc_stream_tail + 1) % CDC_STREAM_BUF_SIZE;
        
        if (c == ';' || c == '\n' || c == '\r') {
            if (pos > 0) {
                if (pos >= FRAME_MAX_LEN) pos = FRAME_MAX_LEN - 1;
                line[pos] = '\0';
                
                // 检查数据格式：确保包含12个逗号分隔的数字
                char *p = line;
                int comma_count = 0;
                int digit_count = 0;
                while (*p) {
                    if (*p == ',') comma_count++;
                    if (*p >= '0' && *p <= '9') digit_count++;
                    p++;
                }
                
                // 只有格式正确（11个逗号分隔12个数字，且有足够数字）才处理
                if (comma_count == 11 && digit_count > 12) {
                    // 复制为最新帧（覆盖）
                    strncpy(latest_frame, line, FRAME_MAX_LEN-1);
                    latest_frame[FRAME_MAX_LEN-1] = '\0';
                    frame_ready = 1;
                }
                pos = 0;
            } else {
                // 忽略空行
                pos = 0;
            }
        } else {
            if (pos < FRAME_MAX_LEN - 1) {
                line[pos++] = (char)c;
            } else {
                // 超长则丢弃并重置
                pos = 0;
            }
        }
    }
    
    cdc_data_available = (cdc_stream_tail != cdc_stream_head) ? 1 : 0;
}

// --- 优化：解析最新帧为传感器数据 ---
int parse_latest_frame_to_sensors(uint32_t sensor_values[]) {
    uint32_t current_time = HAL_GetTick();

    // 检查是否有新数据
    if (frame_ready) {
        frame_ready = 0; // consume

        char *p = latest_frame;
        // 找第一个数字字符
        while (*p && !((*p >= '0' && *p <= '9') || *p == '-' )) p++;
        if (!*p) return 0;

        // 解析 up to 12 ints - 使用更高效的atoi实现
        for (int i = 0; i < 12; ++i) {
            // 快速整数解析：手动实现atoi
            int sign = 1;
            int val = 0;
            if (*p == '-') { sign = -1; ++p; }
            uint8_t any = 0;
            while (*p >= '0' && *p <= '9') {
                val = val * 10 + (*p - '0');
                ++p;
                any = 1;
            }
            if (!any) {
                // 解析失败，恢复frame_ready以便下次重试
                frame_ready = 1;
                return 0;
            }
            sensor_values[i] = (uint32_t)(val * sign);
            // 跳过分隔符
            while (*p && (*p == ',' || *p == ' ' || *p == '\t')) ++p;
        }

        // 保存为上次有效的传感器数据
        for (int i = 0; i < 12; i++) {
            last_sensor_values[i] = sensor_values[i];
        }
        last_sensor_valid = 1;
        last_sensor_time = current_time;

        // 更新统计
        last_line_time_ms = current_time;
        data_receive_count++;
        return 1;
    } else if (last_sensor_valid && (current_time - last_sensor_time < SENSOR_TIMEOUT_MS)) {
        // 没有新数据，但上次数据未超时，使用上次数据继续检测
        for (int i = 0; i < 12; i++) {
            sensor_values[i] = last_sensor_values[i];
        }
        return 1;
    } else {
        // 超时，重置为全0
        for (int i = 0; i < 12; i++) {
            sensor_values[i] = 0;
        }
        return 1;
    }
}

void display_posture_prediction(void) {
  // 首次初始化时生成固定部分命令
  if (!display_initialized) {
    enqueue_clear_cmd(DARK_BLUE);
    enqueue_text_cmd(0, 0, "12-Sensor Posture System", WHITE, DARK_BLUE);
    enqueue_text_cmd(0, 40, "Posture:", WHITE, DARK_BLUE);
    enqueue_text_cmd(0, 70, "Data Rx:", WHITE, DARK_BLUE);
    enqueue_text_cmd(0, 100, "Predictions:", WHITE, DARK_BLUE);
    enqueue_text_cmd(0, 130, "Time:", WHITE, DARK_BLUE);
    enqueue_text_cmd(0, 160, "Status:", WHITE, DARK_BLUE);
    enqueue_text_cmd(0, 190, "Alert:", WHITE, DARK_BLUE);
    
    display_initialized = 1;
  }
  
  // 只更新变化的预测结果
  if (current_posture != last_displayed_posture) {
    const char* posture_names[] = {"Left", "Normal", "Right"};
    uint16_t posture_colors[] = {YELLOW, GREEN, YELLOW};
    enqueue_text_cmd(80, 40, posture_names[current_posture], 
                     posture_colors[current_posture], DARK_BLUE);
    last_displayed_posture = current_posture;
  }
  
  // 只更新变化的接收计数
  if (data_receive_count != last_displayed_receive_count) {
    enqueue_number_cmd(80, 70, data_receive_count, CYAN, DARK_BLUE);
    last_displayed_receive_count = data_receive_count;
  }
  
  // 只更新变化的预测计数
  if (prediction_count != last_displayed_prediction_count) {
    enqueue_number_cmd(100, 100, prediction_count, GREEN, DARK_BLUE);
    last_displayed_prediction_count = prediction_count;
  }
  
  // 时间更新（每秒）
  static uint32_t last_time_update = 0;
  uint32_t current_time = HAL_GetTick();
  if (current_time - last_time_update >= 1000) {
    char time_buf[32];
    snprintf(time_buf, sizeof(time_buf), "%lums", current_time);
    enqueue_text_cmd(60, 130, time_buf, WHITE, DARK_BLUE);
    last_time_update = current_time;
  }
  
  // 数据状态（每500ms）
  static uint32_t last_status_update = 0;
  if (current_time - last_status_update >= 500) {
    // 使用frame_ready和cdc_data_available来判断数据状态
    int data_available = (frame_ready || cdc_data_available);
    const char* status_text = data_available ? "Ready" : "Wait";
    enqueue_text_cmd(70, 160, status_text, GREEN, DARK_BLUE);
    last_status_update = current_time;
  }
  
  // 警报状态显示（每500ms）
  static uint32_t last_alert_update = 0;
  if (current_time - last_alert_update >= 500) {
    const char* alert_text = alert_active ? "ACTIVE" : "OK";
    uint16_t alert_color = alert_active ? RED : GREEN;
    enqueue_text_cmd(60, 190, alert_text, alert_color, DARK_BLUE);
    last_alert_update = current_time;
  }
}

// --- 震动器和LED控制函数 ---
void vibration_control(uint8_t enable) {
    HAL_GPIO_WritePin(GPIOE, GPIO_PIN_2, enable ? GPIO_PIN_SET : GPIO_PIN_RESET);
}

void led_alert_control(uint8_t enable) {
    HAL_GPIO_WritePin(GPIOE, GPIO_PIN_3, enable ? GPIO_PIN_SET : GPIO_PIN_RESET);
}

void posture_alert_init(void) {
    memset(&posture_stats, 0, sizeof(posture_stats));
    posture_stats.window_start_time = HAL_GetTick();
    alert_active = 0;
    continuous_normal_start = 0;
    vibration_control(0);
    led_alert_control(0);
}

void posture_alert_update(int current_posture) {
    uint32_t current_time = HAL_GetTick();
    
    // 检查是否需要重置统计窗口
    if (current_time - posture_stats.window_start_time >= ALERT_WINDOW_MS) {
        // 重置统计窗口
        memset(&posture_stats, 0, sizeof(posture_stats));
        posture_stats.window_start_time = current_time;
    }
    
    // 更新统计计数
    posture_stats.total_count++;
    switch(current_posture) {
        case LABEL_LEFT: posture_stats.left_count++; break;
        case LABEL_RIGHT: posture_stats.right_count++; break;
        case LABEL_NORMAL: posture_stats.normal_count++; break;
    }
}

void posture_alert_handler(void) {
    uint32_t current_time = HAL_GetTick();

    if (posture_stats.total_count >= MIN_SAMPLES) {
        float normal_ratio = (float)posture_stats.normal_count / posture_stats.total_count;

        if (normal_ratio >= ALERT_THRESHOLD) {
            // normal比例达到90%，触发震动和LED
            if (!alert_active) {
                alert_active = 1;
                vibration_control(1);
                led_alert_control(1);
                bluetooth_printf("ALERT: Normal posture detected (%.1f%%)", normal_ratio * 100);
            }
            continuous_normal_start = 0;  // 重置异常计时
        } else {
            // 开始连续异常计时（left或right）
            if (continuous_normal_start == 0) {
                continuous_normal_start = current_time;
            } else if (current_time - continuous_normal_start >= RECOVERY_DELAY_MS) {
                // 连续left或right超过2秒，关闭警报
                if (alert_active) {
                    alert_active = 0;
                    vibration_control(0);
                    led_alert_control(0);
                    bluetooth_printf("ALERT: Posture abnormal");
                }
                continuous_normal_start = 0;
            }
        }
    }

    // 调试输出统计信息
    if (debug_enabled && posture_stats.total_count % 20 == 0 && posture_stats.total_count > 0) {
        float normal_ratio = (float)posture_stats.normal_count / posture_stats.total_count;
        bluetooth_printf("Stats: Total=%d, L=%d, R=%d, N=%d, Normal=%.1f%%",
            posture_stats.total_count, posture_stats.left_count, posture_stats.right_count,
            posture_stats.normal_count, normal_ratio * 100);
    }
}

// --- 保留原有接口，调用优化版本 ---
int parse_latest_sensor_data(uint32_t sensor_values[]){
    // 先尝试快速解析流
    fast_parse_usb_stream();
    
    // 然后尝试解析最新帧
    return parse_latest_frame_to_sensors(sensor_values);
}

/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */

// --- Phase 1: 显示队列操作实现 ---
static uint8_t enqueue_text_cmd(uint16_t x, uint16_t y, const char* text, 
                                uint16_t color, uint16_t bg_color) {
    uint8_t next_tail = (queue_tail + 1) % DISPLAY_QUEUE_SIZE;
    if (next_tail == queue_head) {
        return 0; // 队列满
    }
    
    display_cmd_t* cmd = &display_queue[queue_tail];
    cmd->type = DISPLAY_CMD_TEXT;
    cmd->x = x;
    cmd->y = y;
    cmd->color = color;
    cmd->bg_color = bg_color;
    strncpy(cmd->text, text, sizeof(cmd->text) - 1);
    cmd->text[sizeof(cmd->text) - 1] = '\0';
    
    queue_tail = next_tail;
    display_need_refresh = 1;
    return 1;
}

static uint8_t enqueue_number_cmd(uint16_t x, uint16_t y, uint32_t number, 
                                  uint16_t color, uint16_t bg_color) {
    uint8_t next_tail = (queue_tail + 1) % DISPLAY_QUEUE_SIZE;
    if (next_tail == queue_head) {
        return 0; // 队列满
    }
    
    display_cmd_t* cmd = &display_queue[queue_tail];
    cmd->type = DISPLAY_CMD_NUMBER;
    cmd->x = x;
    cmd->y = y;
    cmd->color = color;
    cmd->bg_color = bg_color;
    cmd->number = number;
    snprintf(cmd->text, sizeof(cmd->text), "%lu", number);
    
    queue_tail = next_tail;
    display_need_refresh = 1;
    return 1;
}

static uint8_t enqueue_clear_cmd(uint16_t color) {
    uint8_t next_tail = (queue_tail + 1) % DISPLAY_QUEUE_SIZE;
    if (next_tail == queue_head) {
        return 0; // 队列满
    }
    
    display_cmd_t* cmd = &display_queue[queue_tail];
    cmd->type = DISPLAY_CMD_CLEAR;
    cmd->color = color;
    
    queue_tail = next_tail;
    display_need_refresh = 1;
    return 1;
}

static void process_display_queue(void) {
    while (queue_head != queue_tail) {
        display_cmd_t* cmd = &display_queue[queue_head];
        
        switch(cmd->type) {
            case DISPLAY_CMD_TEXT:
                if (use_double_buffer) {
                    // 在后台缓冲区绘制文本
                    // 注意：这里需要修改LCD_DrawString以支持缓冲区绘制
                    // 暂时保持原有实现，后续优化
                    LCD_DrawString(cmd->x, cmd->y, cmd->text, cmd->color, cmd->bg_color);
                } else {
                    LCD_DrawString(cmd->x, cmd->y, cmd->text, cmd->color, cmd->bg_color);
                }
                break;
                
            case DISPLAY_CMD_NUMBER:
                if (use_double_buffer) {
                    // 在后台缓冲区绘制数字
                    LCD_DrawString(cmd->x, cmd->y, cmd->text, cmd->color, cmd->bg_color);
                } else {
                    LCD_DrawString(cmd->x, cmd->y, cmd->text, cmd->color, cmd->bg_color);
                }
                break;
                
            case DISPLAY_CMD_CLEAR:
                if (use_double_buffer) {
                    // 清空后台缓冲区
                    uint16_t* back_buffer = BACK_BUFFER();
                    uint16_t color_value = cmd->color;
                    // 设置整个后台缓冲区为指定颜色
                    for (uint32_t i = 0; i < LCD_BUFFER_SIZE / 2; i++) {
                        back_buffer[i] = color_value;
                    }
                    buffer_swap_pending = 1;
                } else {
                    LCD_Clear(cmd->color);
                }
                break;
        }
        
        queue_head = (queue_head + 1) % DISPLAY_QUEUE_SIZE;
    }
    display_need_refresh = 0;
    
    // 如果使用双缓冲且有更新，标记需要交换缓冲区
    if (use_double_buffer) {
        buffer_swap_pending = 1;
    }
}

/* USER CODE END 0 */

/* USER CODE BEGIN 1 */

// --- Phase 3: 双缓冲系统实现 ---
static void double_buffer_init(void) {
    // 初始化双缓冲区
    memset(lcd_buffer_1, 0, sizeof(lcd_buffer_1));
    memset(lcd_buffer_2, 0, sizeof(lcd_buffer_2));
    front_buffer_is_1 = 1;
    buffer_swap_pending = 0;
}

static void swap_buffers(void) {
    if (buffer_swap_pending) {
        // 切换前台缓冲区标志
        front_buffer_is_1 = !front_buffer_is_1;
        buffer_swap_pending = 0;
        
        // 将新的前台缓冲区内容刷新到LCD
        flush_back_buffer_to_lcd();
    }
}

static void flush_back_buffer_to_lcd(void) {
    // 将前台缓冲区内容传输到LCD
    // 这里需要根据LCD驱动实现具体的传输逻辑
    // 暂时使用简化的实现

    // 方案1: 逐块传输（减少单次传输时间）
    const uint16_t block_height = 32;  // 每次传输32行
    const uint16_t total_blocks = LCD_HEIGHT / block_height;

    for (uint16_t block = 0; block < total_blocks; block++) {
        // 这里应该调用LCD的块传输函数
        // LCD_DrawBitmap(0, block * block_height, LCD_WIDTH, block_height, &FRONT_BUFFER()[block * block_height * LCD_WIDTH]);

        // 为了避免阻塞，可以分多次传输
        if (block % 4 == 0) {
            // 每4块检查一次其他任务
            // 可以在这里让出CPU时间
        }
    }
}

/* USER CODE END 1 */

// --- Phase 2: 定时器中断实现 ---
static void display_timer_init(void) {
    // 使用SysTick作为显示定时器 (简化实现)
    // 在SysTick_Handler中设置display_timer_flag
}

// Phase 2: 使用SysTick简化实现，无需额外定时器
// void HAL_TIM_PeriodElapsedCallback(TIM_HandleTypeDef *htim) {
//     if (htim == &htim3) {  // 如果使用TIM3作为显示定时器
//         display_timer_flag = 1;
//         display_frame_count++;
//     }
// }

// 简化版本：在SysTick中触发显示刷新
void display_sys_tick_handler(void) {
    static uint16_t sys_tick_counter = 0;
    sys_tick_counter++;
    
    // 每40ms触发一次 (25 FPS)
    if (sys_tick_counter >= FRAME_INTERVAL_MS) {
        sys_tick_counter = 0;
        display_timer_flag = 1;
        display_frame_count++;
    }
}

// --- Phase 2: 显示任务处理函数 ---
void display_task_handler(void) {
    if (display_timer_flag) {
        display_timer_flag = 0;
        
        // 处理显示队列
        if (display_need_refresh) {
            process_display_queue();
        }
        
        // --- Phase 3: 双缓冲交换 ---
        if (use_double_buffer) {
            swap_buffers();
        }
    }
}

/* USER CODE END 1 */

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{
  /* USER CODE BEGIN 1 */

  /* USER CODE END 1 */

  /* MPU Configuration--------------------------------------------------------*/
  MPU_Config();

  /* MCU Configuration--------------------------------------------------------*/
  HAL_Init();

  /* USER CODE BEGIN Init */

  /* USER CODE END Init */

  /* Configure the system clock */
  SystemClock_Config();

  /* USER CODE BEGIN SysInit */

  /* USER CODE END SysInit */

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  MX_SPI2_Init();
  MX_USB_HOST_Init();
  /* Keep runtime USBH logging disabled by default (we only want raw
   * USB->UART passthrough). If you need logs later enable them at runtime. */
  extern void usbh_enable_runtime_logging(uint8_t enable);
  /* 关闭运行时日志，保持仅做透明的 USB->UART 数据透传（不输出调试日志）。 */
  usbh_enable_runtime_logging(0);
  usb_dbg_set_log_mask(0);
  /* Initialize USART2 for log forwarding (PA2=TX, PA3=RX) */
  MX_USART2_UART_Init();

  /* Quick UART send test: enqueue a short test line to verify TX path
   * (uses non-blocking usb_dbg_uart_send -> IT/DMA). This helps confirm
   * wiring and that the IRQ/IT fallback works even if DMA isn't configured.
   */
  HAL_Delay(50);

  /* USER CODE BEGIN 2 */
  // Initialize LCD
  HAL_GPIO_WritePin(LCD_BLK_PORT, LCD_BLK_PIN, GPIO_PIN_SET);
  HAL_Delay(100);

  LCD_Reset();
  LCD_Init();
  LCD_Clear(DARK_BLUE);
  
  // --- Phase 2: 显示定时器初始化 ---
  display_timer_init();
  
  // --- Phase 3: 双缓冲系统初始化 ---
  double_buffer_init();
  
  // 简单测试：绘制几个像素点确认LCD工作
  LCD_DrawPixel(10, 10, WHITE);
  LCD_DrawPixel(20, 20, RED);
  LCD_DrawPixel(30, 30, GREEN);
  HAL_Delay(1000);
  
  // 测试字符显示
  LCD_DrawString(0, 50, "TEST", WHITE, DARK_BLUE);
  HAL_Delay(1000);
  
  // 初始化显示为坐姿预测界面
  display_posture_prediction();
  // 示例测试已迁移到 lcd 驱动内的 LCD_DoSampleDraw12()，如需启用请调用该函数
  
  // LED指示启动完成
  HAL_GPIO_WritePin(GPIOA, GPIO_PIN_1, GPIO_PIN_SET);
  HAL_Delay(200);
  HAL_GPIO_WritePin(GPIOA, GPIO_PIN_1, GPIO_PIN_RESET);
  
  // 初始化警报系统
  posture_alert_init();
  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  while (1)
  {
    /* USER CODE END WHILE */

    /* USER CODE BEGIN 3 */
    // 获取当前时间
    uint32_t current_time = HAL_GetTick();
    
    // 处理UART发送缓冲区数据
    if (!uart_tx_busy && uart_tx_head != uart_tx_tail) {
      // 计算连续可发送的数据长度
      uint32_t len;
      if (uart_tx_head > uart_tx_tail) {
        // 数据连续，直接发送
        len = uart_tx_head - uart_tx_tail;
      } else {
        // 数据跨越边界，只发送到缓冲区末尾的部分
        len = UART_TX_BUF_SIZE - uart_tx_tail;
      }
      
      if (len > 0) {
        uart_tx_busy = 1;
        uart_tx_sending_len = len;  // 记录发送长度
        HAL_UART_Transmit_IT(&huart2, &uart_tx_buffer[uart_tx_tail], len);
      }
    }
    
    // USB Host处理
    MX_USB_HOST_Process();
    
    // --- 优化：快速解析USB字节流，只保留最新帧 ---
    fast_parse_usb_stream();
    
    // 数据驱动的预测模式：永远只处理最新数据，添加预测间隔限制
    static uint32_t last_prediction_time = 0;
    static const uint32_t MIN_PREDICTION_INTERVAL_MS = 100; // 最小预测间隔100ms
    static uint32_t successful_predictions = 0;
    static uint32_t failed_predictions = 0;
    
    if (!prediction_in_progress && (current_time - last_prediction_time >= MIN_PREDICTION_INTERVAL_MS)) {
      prediction_in_progress = 1;
      
      uint32_t sensor_values[12];
      // 只有当新的完整帧到达时才解析并预测
      if (parse_latest_frame_to_sensors(sensor_values)) {
        // 使用静态数组避免重复栈分配
        static float sensor_data[12];

        for (int i = 0; i < 12; i++) {
          sensor_data[i] = (float)sensor_values[i];
        }
        
        // 调用SVM预测函数
        current_posture = predict_posture_svm(sensor_data);
        prediction_count++;
        successful_predictions++;
        last_prediction_time = current_time;
      } else {
        failed_predictions++;
      }
      
      prediction_in_progress = 0;
      
      // 更新警报系统统计
      posture_alert_update(current_posture);
    }
    
    // --- Phase 2: 业务逻辑与显示分离 ---
    // 每100ms生成显示命令（业务逻辑）
    static uint32_t last_display_update = 0;
    if ((current_time - last_display_update) >= 100) {
      last_display_update = current_time;
      display_posture_prediction();  // 生成显示命令
    }
    
    // 显示处理移到定时器中断中，主循环不再处理显示
    
    // --- Phase 2: 显示任务处理 (非阻塞) ---
    display_task_handler();
    
    // --- 震动器和LED警报处理 ---
    posture_alert_handler();
  }
  /* USER CODE END 3 */
}

/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  HAL_PWREx_ConfigSupply(PWR_LDO_SUPPLY);

  __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE3);

  while (!__HAL_PWR_GET_FLAG(PWR_FLAG_VOSRDY))
  {
  }

  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSI48 | RCC_OSCILLATORTYPE_HSI;
  RCC_OscInitStruct.HSIState = RCC_HSI_DIV1;
  RCC_OscInitStruct.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
  RCC_OscInitStruct.HSI48State = RCC_HSI48_ON;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSI;
  RCC_OscInitStruct.PLL.PLLM = 4;
  RCC_OscInitStruct.PLL.PLLN = 10;
  RCC_OscInitStruct.PLL.PLLP = 2;
  RCC_OscInitStruct.PLL.PLLQ = 2;
  RCC_OscInitStruct.PLL.PLLR = 2;
  RCC_OscInitStruct.PLL.PLLRGE = RCC_PLL1VCIRANGE_3;
  RCC_OscInitStruct.PLL.PLLVCOSEL = RCC_PLL1VCOMEDIUM;
  RCC_OscInitStruct.PLL.PLLFRACN = 0;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_SYSCLK |
                                RCC_CLOCKTYPE_PCLK1 | RCC_CLOCKTYPE_PCLK2 |
                                RCC_CLOCKTYPE_D3PCLK1 | RCC_CLOCKTYPE_D1PCLK1;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_HSI;
  RCC_ClkInitStruct.SYSCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_HCLK_DIV1;
  RCC_ClkInitStruct.APB3CLKDivider = RCC_APB3_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_APB1_DIV1;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_APB2_DIV2;
  RCC_ClkInitStruct.APB4CLKDivider = RCC_APB4_DIV1;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_1) != HAL_OK)
  {
    Error_Handler();
  }
}

/**
  * @brief SPI2 Initialization Function
  * @param None
  * @retval None
  */
static void MX_SPI2_Init(void)
{
  hspi2.Instance = SPI2;
  hspi2.Init.Mode = SPI_MODE_MASTER;
  hspi2.Init.Direction = SPI_DIRECTION_2LINES;
  hspi2.Init.DataSize = SPI_DATASIZE_8BIT;
  hspi2.Init.CLKPolarity = SPI_POLARITY_HIGH;
  hspi2.Init.CLKPhase = SPI_PHASE_2EDGE;
  hspi2.Init.NSS = SPI_NSS_SOFT;
  hspi2.Init.BaudRatePrescaler = SPI_BAUDRATEPRESCALER_4;
  hspi2.Init.FirstBit = SPI_FIRSTBIT_MSB;
  hspi2.Init.TIMode = SPI_TIMODE_DISABLE;
  hspi2.Init.CRCCalculation = SPI_CRCCALCULATION_DISABLE;
  hspi2.Init.CRCPolynomial = 0x0;
  hspi2.Init.NSSPMode = SPI_NSS_PULSE_ENABLE;
  hspi2.Init.NSSPolarity = SPI_NSS_POLARITY_LOW;
  hspi2.Init.FifoThreshold = SPI_FIFO_THRESHOLD_01DATA;
  hspi2.Init.TxCRCInitializationPattern = SPI_CRC_INITIALIZATION_ALL_ZERO_PATTERN;
  hspi2.Init.RxCRCInitializationPattern = SPI_CRC_INITIALIZATION_ALL_ZERO_PATTERN;
  hspi2.Init.MasterSSIdleness = SPI_MASTER_SS_IDLENESS_00CYCLE;
  hspi2.Init.MasterInterDataIdleness = SPI_MASTER_INTERDATA_IDLENESS_00CYCLE;
  hspi2.Init.MasterReceiverAutoSusp = SPI_MASTER_RX_AUTOSUSP_DISABLE;
  hspi2.Init.MasterKeepIOState = SPI_MASTER_KEEP_IO_STATE_DISABLE;
  hspi2.Init.IOSwap = SPI_IO_SWAP_DISABLE;
  if (HAL_SPI_Init(&hspi2) != HAL_OK)
  {
    Error_Handler();
  }
}

/**
  * @brief USART2 Initialization Function
  * @param None
  * @retval None
  */
static void MX_USART2_UART_Init(void)
{
  /* USER CODE BEGIN USART2_Init 0 */

  /* USER CODE END USART2_Init 0 */

  /* USER CODE BEGIN USART2_Init 1 */

  /* USER CODE END USART2_Init 1 */
  huart2.Instance = USART2;
  huart2.Init.BaudRate = 9600;
  huart2.Init.WordLength = UART_WORDLENGTH_8B;
  huart2.Init.StopBits = UART_STOPBITS_1;
  huart2.Init.Parity = UART_PARITY_NONE;
  huart2.Init.Mode = UART_MODE_TX_RX;
  huart2.Init.HwFlowCtl = UART_HWCONTROL_NONE;
  huart2.Init.OverSampling = UART_OVERSAMPLING_16;
  huart2.Init.OneBitSampling = UART_ONE_BIT_SAMPLE_DISABLE;
  huart2.Init.ClockPrescaler = UART_PRESCALER_DIV1;
  huart2.AdvancedInit.AdvFeatureInit = UART_ADVFEATURE_NO_INIT;
  if (HAL_UART_Init(&huart2) != HAL_OK)
  {
    Error_Handler();
  }
  if (HAL_UARTEx_SetTxFifoThreshold(&huart2, UART_TXFIFO_THRESHOLD_1_8) != HAL_OK)
  {
    Error_Handler();
  }
  if (HAL_UARTEx_SetRxFifoThreshold(&huart2, UART_RXFIFO_THRESHOLD_1_8) != HAL_OK)
  {
    Error_Handler();
  }
  if (HAL_UARTEx_DisableFifoMode(&huart2) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN USART2_Init 2 */
  HAL_UART_Receive_DMA(&huart2, cdc_stream_buf, CDC_STREAM_BUF_SIZE);
  /* USER CODE END USART2_Init 2 */

}

/**
  * @brief GPIO Initialization Function
  * @param None
  * @retval None
  */
static void MX_GPIO_Init(void)
{
  GPIO_InitTypeDef GPIO_InitStruct = {0};

  __HAL_RCC_GPIOA_CLK_ENABLE();
  __HAL_RCC_GPIOB_CLK_ENABLE();
  __HAL_RCC_GPIOE_CLK_ENABLE();  // 使能GPIOE时钟

  HAL_GPIO_WritePin(GPIOA, GPIO_PIN_1, GPIO_PIN_RESET);
  HAL_GPIO_WritePin(GPIOB, GPIO_PIN_0 | GPIO_PIN_1 | GPIO_PIN_12, GPIO_PIN_RESET);
  HAL_GPIO_WritePin(GPIOE, GPIO_PIN_2 | GPIO_PIN_3, GPIO_PIN_RESET);  // 初始化震动器和LED为关闭状态

  GPIO_InitStruct.Pin = GPIO_PIN_1;
  GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(GPIOA, &GPIO_InitStruct);

  GPIO_InitStruct.Pin = GPIO_PIN_0 | GPIO_PIN_1 | GPIO_PIN_12;
  GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(GPIOB, &GPIO_InitStruct);

  // PE2 - 震动器, PE3 - LED警报
  GPIO_InitStruct.Pin = GPIO_PIN_2 | GPIO_PIN_3;
  GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(GPIOE, &GPIO_InitStruct);

  HAL_SYSCFG_AnalogSwitchConfig(SYSCFG_SWITCH_PA1, SYSCFG_SWITCH_PA1_CLOSE);
}

/* USER CODE BEGIN 4 */
// CDC接收回调函数 - 快速处理数据（包含UART转发）
void USBH_CDC_ReceiveCallback(USBH_HandleTypeDef *phost) {
  uint32_t rx_len = USBH_CDC_GetLastReceivedDataSize(phost);
  if (rx_len > 0) {
    /* 将数据放入UART发送缓冲区（CDC到UART透传） */
    for (uint32_t i = 0; i < rx_len; i++) {
      uint32_t next = (uart_tx_head + 1) % UART_TX_BUF_SIZE;
      if (next != uart_tx_tail) {  // 缓冲区未满
        uart_tx_buffer[uart_tx_head] = CDC_RX_Buffer[i];
        uart_tx_head = next;
      }
    }
    
    /* 将数据放入环形缓冲供解析使用 */
    for (uint32_t i = 0; i < rx_len; i++) {
      uint32_t next = (cdc_stream_head + 1) % CDC_STREAM_BUF_SIZE;
      if (next == cdc_stream_tail) {
        /* Buffer full: drop oldest byte to make room */
        cdc_stream_tail = (cdc_stream_tail + 1) % CDC_STREAM_BUF_SIZE;
      }
      cdc_stream_buf[cdc_stream_head] = CDC_RX_Buffer[i];
      cdc_stream_head = next;
    }
    cdc_data_available = 1;
    
    /* Re-arm USB receive quickly */
    USBH_CDC_Receive(phost, CDC_RX_Buffer, sizeof(CDC_RX_Buffer));
  }
}

// UART发送完成回调 - 处理蓝牙数据转发
void HAL_UART_TxCpltCallback(UART_HandleTypeDef *huart) {
  if (huart->Instance == USART2) {  // UART2 - 蓝牙
    // 更新尾指针 - 使用记录的发送长度
    uart_tx_tail = (uart_tx_tail + uart_tx_sending_len) % UART_TX_BUF_SIZE;
    uart_tx_busy = 0;
    uart_tx_sending_len = 0;
  }
}

/* USER CODE END 4 */

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
  __disable_irq();
  while (1)
  {
  }
  /* USER CODE END Error_Handler_Debug */
}

/**
  * @brief  Configure the MPU attributes
  * @param  None
  * @retval None
  */
static void MPU_Config(void)
{
  MPU_Region_InitTypeDef MPU_InitStruct = {0};

  HAL_MPU_Disable();

  MPU_InitStruct.Enable = MPU_REGION_ENABLE;
  MPU_InitStruct.Number = MPU_REGION_NUMBER0;
  MPU_InitStruct.BaseAddress = 0x0;
  MPU_InitStruct.Size = MPU_REGION_SIZE_4GB;
  MPU_InitStruct.SubRegionDisable = 0x87;
  MPU_InitStruct.TypeExtField = MPU_TEX_LEVEL0;
  MPU_InitStruct.AccessPermission = MPU_REGION_NO_ACCESS;
  MPU_InitStruct.DisableExec = MPU_INSTRUCTION_ACCESS_DISABLE;
  MPU_InitStruct.IsShareable = MPU_ACCESS_SHAREABLE;
  MPU_InitStruct.IsCacheable = MPU_ACCESS_NOT_CACHEABLE;
  MPU_InitStruct.IsBufferable = MPU_ACCESS_NOT_BUFFERABLE;

  HAL_MPU_ConfigRegion(&MPU_InitStruct);

  HAL_MPU_Enable(MPU_PRIVILEGED_DEFAULT);
}