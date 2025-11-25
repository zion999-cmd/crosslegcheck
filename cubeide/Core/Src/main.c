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
#include "usb_dbg.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdarg.h>
#include <stdlib.h>
#include "posture_model.h"
#include "posture_prediction.h"
/* USER CODE END Includes */

/* Private variables ---------------------------------------------------------*/
SPI_HandleTypeDef hspi2;
UART_HandleTypeDef huart2;

/* USER CODE BEGIN PV */
// DMA传输状态标志 - LCD需要
volatile uint8_t dma_transfer_complete = 1;

// CDC数据缓冲区
uint8_t CDC_RX_Buffer[512];

// USB Host相关变量
extern USBH_HandleTypeDef hUsbHostFS;
extern ApplicationTypeDef Appli_state;
// --- CDC 流处理 (环形缓冲, 在 callback 写入, 主循环解析) ---
#define CDC_STREAM_BUF_SIZE 1024
uint8_t cdc_stream_buf[CDC_STREAM_BUF_SIZE];
volatile uint32_t cdc_stream_head = 0; // 写指针
volatile uint32_t cdc_stream_tail = 0; // 读指针
volatile uint8_t cdc_data_available = 0; // 表示有新数据
volatile float last_pressure = 0.0f; // 最近解析出的压力值
// 额外诊断变量
volatile uint32_t last_rx_len = 0; // 上一次回调收到的字节数
char last_rx_preview[64] = {0}; // 回显最近接收到的数据（预览）
char last_line[128] = {0}; // 最后解析出的完整行文本
volatile uint32_t last_line_time_ms = 0; // 上次成功解析行的时间戳 (ms)
// 解析得到的最近一行的数值（最多 12 个传感器）
float last_values[12] = {0.0f};
int last_values_count = 0;
volatile uint8_t last_values_ready = 0; // 标志：最近一行的值可用

// 解析状态：用于主循环调用
void process_cdc_stream(void);

// 用于屏幕填充的 256 元素矩阵（列优先）
static uint32_t sensor_matrix[256] = {0};
// 12 个关键传感器对应的索引（与 create_12_sensor_model 中的一致）
// 按原始传感器顺序（x1..x12 对应的 256 索引）：
// x1->48, x2->80, x3->112, x4->176, x5->87, x6->103,
// x7->88, x8->89, x9->104, x10->105, x11->91, x12->107
static const uint16_t sensor_indices_12[12] = {48, 80, 87, 88, 89, 91, 103, 104, 105, 107, 112, 176};

// 标志：新的传感器值已就绪，等待下次绘制（由 process_cdc_stream 设置）
volatile uint8_t sensor_values_ready = 0;

// 最近解析好的 12 个传感器整数值（供 LCD_UpdateCellsFromValues 使用）
static uint32_t parsed_sensor_values[12] = {0};

// 临时行缓冲（用于解析 CDC 文本行）
#define LINE_BUF_SZ 512
static char line_buf[LINE_BUF_SZ];
static int line_pos = 0;

// 坐姿预测相关变量
static int current_posture = 1; // 默认normal
static uint32_t last_prediction_time = 0;
static const uint32_t PREDICTION_INTERVAL_MS = 50; // 50ms预测一次 (20Hz)
static uint32_t prediction_count = 0;

// 坐姿预测显示函数 - 优化版本，只刷新变化的部分
static uint32_t last_displayed_values[12] = {0};
static int last_displayed_posture = -1;
static uint32_t last_displayed_count = 0;
static uint8_t display_initialized = 0;

void display_posture_prediction(void) {
  char buf[32];
  
  // 首次初始化时绘制固定部分
  if (!display_initialized) {
    LCD_Clear(DARK_BLUE);
    
    // 标题
    LCD_DrawString(0, 0, "12-Sensor Posture Prediction", WHITE, DARK_BLUE);
    
    // 传感器分组标题 - 上移到Y=24，节省空间
    LCD_DrawString(0, 18, "Left Sensors:", WHITE, DARK_BLUE);
    LCD_DrawString(120, 18, "Right Sensors:", WHITE, DARK_BLUE);
    
    // 固定标签 - 下移以充分利用底部空间
    LCD_DrawString(0, 148, "Posture:", WHITE, DARK_BLUE);
    LCD_DrawString(0, 166, "Count:", WHITE, DARK_BLUE);
    LCD_DrawString(0, 184, "Time:", WHITE, DARK_BLUE);
    LCD_DrawString(0, 202, "Status:", WHITE, DARK_BLUE);
    LCD_DrawString(0, 220, "Data Rate:", WHITE, DARK_BLUE);
    
    display_initialized = 1;
  }
  
  // 只更新变化的传感器值 - 间距从12像素改为8像素，起始位置Y=40
  int left_idx[] = {0, 1, 4, 5, 8, 9}; // 左侧传感器在数组中的索引
  int right_idx[] = {2, 3, 6, 7, 10, 11}; // 右侧传感器在数组中的索引
  
  // 左侧传感器值
  for (int i = 0; i < 6; i++) {
    uint32_t current_val = parsed_sensor_values[left_idx[i]];
    if (current_val != last_displayed_values[left_idx[i]]) {
      int sensor_num = (i < 2) ? (i + 1) : (i < 4) ? (i + 3) : (i + 7); // 传感器编号: 1,2,5,6,9,10
      snprintf(buf, sizeof(buf), "S%d:%4d", sensor_num, (int)current_val);
      LCD_DrawString(0, 40 + i * 18, buf, CYAN, DARK_BLUE);
      last_displayed_values[left_idx[i]] = current_val;
    }
  }
  
  // 右侧传感器值
  for (int i = 0; i < 6; i++) {
    uint32_t current_val = parsed_sensor_values[right_idx[i]];
    if (current_val != last_displayed_values[right_idx[i]]) {
      int sensor_num = (i < 2) ? (i + 3) : (i < 4) ? (i + 5) : (i + 9); // 传感器编号: 3,4,7,8,11,12
      snprintf(buf, sizeof(buf), "S%d:%4d", sensor_num, (int)current_val);
      LCD_DrawString(120, 40 + i * 18, buf, CYAN, DARK_BLUE);
      last_displayed_values[right_idx[i]] = current_val;
    }
  }
  
  // 只更新变化的预测结果
  if (current_posture != last_displayed_posture) {
    const char* posture_names[] = {"Left", "Normal", "Right"};
    uint16_t posture_colors[] = {YELLOW, GREEN, YELLOW};
    LCD_DrawString(70, 148, posture_names[current_posture], posture_colors[current_posture], DARK_BLUE);
    last_displayed_posture = current_posture;
  }
  
  // 只更新变化的计数
  if (prediction_count != last_displayed_count) {
    snprintf(buf, sizeof(buf), "%lu", prediction_count);
    LCD_DrawString(50, 166, buf, WHITE, DARK_BLUE);
    last_displayed_count = prediction_count;
  }
  
  // 时间总是更新（但可以降低频率）
  static uint32_t last_time_update = 0;
  uint32_t current_time = HAL_GetTick();
  if (current_time - last_time_update >= 1000) { // 每秒更新一次时间
    snprintf(buf, sizeof(buf), "%lums", current_time);
    LCD_DrawString(50, 184, buf, WHITE, DARK_BLUE);
    last_time_update = current_time;
  }
  
  // 新增：显示数据状态
  static uint32_t last_status_update = 0;
  if (current_time - last_status_update >= 500) { // 每500ms更新一次状态
    snprintf(buf, sizeof(buf), "%s", sensor_values_ready ? "Ready" : "Wait");
    LCD_DrawString(50, 202, buf, GREEN, DARK_BLUE);
    last_status_update = current_time;
  }
  
  // 新增：显示数据速率（每2秒更新）
  static uint32_t last_rate_update = 0;
  static uint32_t last_prediction_count = 0;
  if (current_time - last_rate_update >= 2000) {
    uint32_t rate = (prediction_count - last_prediction_count) / 2; // 每秒预测次数
    snprintf(buf, sizeof(buf), "%d/s", (int)rate);
    LCD_DrawString(80, 220, buf, CYAN, DARK_BLUE);
    last_prediction_count = prediction_count;
    last_rate_update = current_time;
  }
}
/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
static void MPU_Config(void);
static void MX_GPIO_Init(void);
void MX_USB_HOST_Init(void);
void MX_USB_HOST_Process(void);
void MX_USART2_UART_Init(void);



// 简化显示逻辑：去掉复杂的显示模式开关，屏幕只用于日志和 CDC 状态
// HUD 行缓存和简单行绘制函数
/* Use more lines to occupy the full 240px height (font 8x16 -> 15 lines max).
 * Use 14 to leave a small margin. */
/* USER CODE BEGIN HUD */
// #define HUD_LINES 14
// static char hud_last[HUD_LINES][64];
// static void hud_draw_line(int idx, uint16_t y, const char *fmt, ...) {
//   if (idx < 0 || idx >= HUD_LINES) return;
//   char buf[64];
//   va_list ap;
//   va_start(ap, fmt);
//   vsnprintf(buf, sizeof(buf), fmt, ap);
//   va_end(ap);
//   // 固定宽度填充，确保短文本会覆盖旧的长文本残留
//   int len = strlen(buf);
//   if (len < 32) {
//     memset(buf + len, ' ', 32 - len);
//     buf[32] = '\0';
//   }
//   if (strncmp(hud_last[idx], buf, sizeof(buf)) != 0) {
//     // 保存并绘制
//     strncpy(hud_last[idx], buf, sizeof(hud_last[idx]) - 1);
//     hud_last[idx][sizeof(hud_last[idx]) - 1] = '\0';
//     LCD_DrawString(0, y, buf, WHITE, DARK_BLUE);
//   }
// }
/* USER CODE END HUD */

/* USER CODE BEGIN PFP */
// 是否启用 USART2 手动 DMA
#define ENABLE_USART2_MANUAL_DMA
/* USER CODE END PFP */

/**
 * @brief  The application entry point.
 * @retval int
 */
int main(void) {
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
  // 初始化显示为坐姿预测界面
  display_posture_prediction();
  // 示例测试已迁移到 lcd 驱动内的 LCD_DoSampleDraw12()，如需启用请调用该函数

  /* Title removed to keep full screen for logs */
  
  // LED指示启动完成
  HAL_GPIO_WritePin(GPIOA, GPIO_PIN_1, GPIO_PIN_SET);
  HAL_Delay(200);
  HAL_GPIO_WritePin(GPIOA, GPIO_PIN_1, GPIO_PIN_RESET);
  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  while (1) {

        /* USER CODE BEGIN 3 */
    // 获取当前时间
    uint32_t current_time = HAL_GetTick();
    
    /* Uptime display removed to avoid frequent LCD updates (reduces CPU load)
       and keep the whole screen available for logs */
    
    // USB Host处理
    MX_USB_HOST_Process();
    

    
    // 优先处理 CDC 环形缓冲（若有数据）以保持及时透传
    if (cdc_data_available) {
      process_cdc_stream();
    }

    // 如果有新的原始行待解析（process_cdc_stream 已将其放入 last_line 并置标志为 2）
    if (last_values_ready == 2) {
      // 解析 last_line (格式: v0,v1,...,v11) 为整数并保存到 parsed_sensor_values
      char *p = last_line;
      char *endptr = NULL;
      int count = 0;
      while (*p != '\0' && count < 12) {
        unsigned long v = strtoul(p, &endptr, 10);
        if (p == endptr) break; // no conversion
        parsed_sensor_values[count] = (uint32_t)v;
        // 立即写入 sensor_matrix 的对应索引（列优先索引表）以便随时可用
        sensor_matrix[sensor_indices_12[count]] = (uint32_t)v;
        count++;
        p = endptr;
        while (*p == ',' || *p == ' ') p++;
      }
      if (count > 0) {
        last_values_count = count;
        sensor_values_ready = 1; // 标记主循环可在下一次绘制周期更新这些格子
      }
      // 重置原始行标志
      last_values_ready = 0;
    }

    // 状态显示 - 每200ms更新（不影响 CDC 转发）- 暂时注释以测试数据透传速度
    /*
    static uint32_t last_status_update = 0;
    if (current_time - last_status_update >= 200) {
      last_status_update = current_time;
      CDC_DebugInfo_Display();
    }
    */

    // 每500ms 刷新屏幕显示（若有新的传感器数据）- 降低频率减少MPU负载
    static uint32_t last_matrix_draw = 0;
    if ((current_time - last_matrix_draw) >= 500) {
      last_matrix_draw = current_time;
      if (sensor_values_ready) {
        // 执行坐姿预测
        if (current_time - last_prediction_time >= PREDICTION_INTERVAL_MS) {
          // 转换传感器数据为浮点数组
          float sensor_data[12];
          for (int i = 0; i < 12; i++) {
            sensor_data[i] = (float)parsed_sensor_values[i];
          }
          
          // 调用预测函数
          current_posture = predict_posture(sensor_data);
          last_prediction_time = current_time;
          prediction_count++;
        }
        
        // 显示坐姿预测结果
        display_posture_prediction();
        
        sensor_values_ready = 0; // 重置标志，等待下次新数据
      }
    }

    // Keep periodic test sends disabled during CDC debug to avoid noise
    (void)current_time;

  /* USER CODE END WHILE */
  }
  /* USER CODE END 3 */
}

/* USER CODE BEGIN CDC_HANDLERS */
// CDC接收回调函数 - 快速转发并处理数据
void USBH_CDC_ReceiveCallback(USBH_HandleTypeDef *phost) {
  uint32_t rx_len = USBH_CDC_GetLastReceivedDataSize(phost);
  if (rx_len > 0) {
    /* 直接使用HAL_UART发送，避免缓冲区积压导致的延迟 */
    extern UART_HandleTypeDef huart2;
    HAL_UART_Transmit(&huart2, CDC_RX_Buffer, rx_len, 100); // 100ms timeout
    
    /* 同时将数据放入环形缓冲供解析使用 */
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

// 解析环形缓冲中的数据，寻找以 ';' 或 '\n' 结尾的行并解析为传感器值
void process_cdc_stream(void) {
  /* Drain a small chunk from the ring buffer and forward it unchanged to
   * the UART via the non-blocking usb_dbg_uart_send(). Also parse incoming
   * ASCII CSV lines (terminated by ';' or '\n') containing up to 12 values
   * in the format: v0,v1,...,v11; Each parsed value is placed into the
   * global sensor_matrix at positions defined by sensor_indices_12[].
   */
  const uint32_t CHUNK_SZ = 64;
  uint8_t tmp[CHUNK_SZ];
  uint32_t copied = 0;

  while (cdc_stream_tail != cdc_stream_head && copied < CHUNK_SZ) {
    tmp[copied++] = cdc_stream_buf[cdc_stream_tail];
    cdc_stream_tail = (cdc_stream_tail + 1) % CDC_STREAM_BUF_SIZE;
  }

  if (copied > 0) {
    // 解析收到的字节，按行（以 ';' 或 '\n' 结尾）保存到 last_line，交由主循环解析处理。
    for (uint32_t i = 0; i < copied; ++i) {
      char ch = (char)tmp[i];
      if (ch == '\r') continue; // 忽略回车
      if (ch == ';' || ch == '\n') {
        // 完成一行，将行缓冲复制到 last_line 并标记可用
        if (line_pos > 0) {
          if (line_pos >= (int)sizeof(last_line)) line_pos = sizeof(last_line) - 1;
          memcpy(last_line, line_buf, line_pos);
          last_line[line_pos] = '\0';
          last_line_time_ms = HAL_GetTick();
          // 标记主循环有新行待解析
          last_values_ready = 2; // 2 表示有待处理的原始行
        }
        line_pos = 0;
      } else {
        if (line_pos < LINE_BUF_SZ - 1) {
          line_buf[line_pos++] = ch;
        } else {
          line_pos = 0; // 溢出则丢弃
        }
      }
    }
  }

  cdc_data_available = (cdc_stream_tail != cdc_stream_head) ? 1 : 0;
}
/* USER CODE END CDC_HANDLERS */


// 系统配置函数
void SystemClock_Config(void) {
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  HAL_PWREx_ConfigSupply(PWR_LDO_SUPPLY);
  __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE3);

  while (!__HAL_PWR_GET_FLAG(PWR_FLAG_VOSRDY)) {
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
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK) {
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

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_1) != HAL_OK) {
    Error_Handler();
  }
}

void MX_SPI2_Init(void) {
  hspi2.Instance = SPI2;
  hspi2.Init.Mode = SPI_MODE_MASTER;
  hspi2.Init.Direction = SPI_DIRECTION_2LINES;
  hspi2.Init.DataSize = SPI_DATASIZE_8BIT;
  hspi2.Init.CLKPolarity = SPI_POLARITY_HIGH;
  hspi2.Init.CLKPhase = SPI_PHASE_2EDGE;
  hspi2.Init.NSS = SPI_NSS_SOFT;
  hspi2.Init.BaudRatePrescaler = SPI_BAUDRATEPRESCALER_8;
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
  if (HAL_SPI_Init(&hspi2) != HAL_OK) {
    Error_Handler();
  }
}

/**
  * @brief USART2 Initialization Function
  * @param None
  * @retval None
  */
void MX_USART2_UART_Init(void)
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

  /* USER CODE END USART2_Init 2 */

}

static void MX_GPIO_Init(void) {
  GPIO_InitTypeDef GPIO_InitStruct = {0};

  __HAL_RCC_GPIOA_CLK_ENABLE();
  __HAL_RCC_GPIOB_CLK_ENABLE();

  HAL_GPIO_WritePin(GPIOA, GPIO_PIN_1, GPIO_PIN_RESET);
  HAL_GPIO_WritePin(GPIOB, GPIO_PIN_0 | GPIO_PIN_1 | GPIO_PIN_12, GPIO_PIN_RESET);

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

  HAL_SYSCFG_AnalogSwitchConfig(SYSCFG_SWITCH_PA1, SYSCFG_SWITCH_PA1_CLOSE);
}

void MPU_Config(void) {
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

void Error_Handler(void) {
  __disable_irq();
  while (1) {
  }
}

