/*
 * WebUI 런타임 설정.
 * apiOrigin: 예측 조회 API 서버 주소. 빈 문자열이면 WebUI를 제공한 서버(같은 출처)의 /api/v1을 호출한다.
 * GitHub Pages 배포 시 .github/workflows/deploy-webui.yml이 저장소 변수 WEBUI_API_ORIGIN 값으로 이 파일을 교체한다.
 */
window.BUSAN_METRO_CONFIG = {
  apiOrigin: '',
};
