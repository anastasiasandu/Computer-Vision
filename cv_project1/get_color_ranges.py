import cv2

image = cv2.imread('/Users/anastasias/cv_project1/aligned/1_09.jpg')
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

def show_HSV(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        pixel = hsv[y, x]
        print(f"HSV: {pixel}")

cv2.namedWindow("image")
cv2.setMouseCallback("image", show_HSV)

while True:
    cv2.imshow("image", image)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cv2.destroyAllWindows()
