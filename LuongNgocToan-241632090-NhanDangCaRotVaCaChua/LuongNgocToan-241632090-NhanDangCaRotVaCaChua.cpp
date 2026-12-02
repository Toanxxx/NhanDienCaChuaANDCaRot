#include <opencv2/opencv.hpp>
#include <iostream>
#include <cstdio>

using namespace cv;
using namespace std;

// Dung const char* thay cho string de tranh xung dot bo nho giua EXE (vc14) va DLL (vc12)
void detectObjects(Mat& mask, Mat& frame, const char* objectName, Scalar color)
{
	// Dung API C (CvMemStorage & CvSeq) thay cho vector<vector<Point>> trong findContours
	CvMemStorage* storage = cvCreateMemStorage(0);
	CvSeq* contours = 0;

	Mat maskCopy = mask.clone();
	IplImage iplMask = maskCopy;

	cvFindContours(&iplMask, storage, &contours, sizeof(CvContour),
		CV_RETR_EXTERNAL, CV_CHAIN_APPROX_SIMPLE);

	for (CvSeq* c = contours; c != NULL; c = c->h_next)
	{
		double area = fabs(cvContourArea(c));

		// Loai bo nhieu nho
		if (area < 800)
			continue;

		Rect rect = cvBoundingRect(c, 0);

		// Ve hinh chu nhat
		rectangle(frame, rect, color, 2);

		// Ghi ten doi tuong
		putText(frame, objectName,
			Point(rect.x, rect.y - 10),
			FONT_HERSHEY_SIMPLEX,
			0.7, color, 2);

		// Hien thi dien tich
		char textArea[50];
		sprintf_s(textArea, "Area: %.0f", area);

		putText(frame, textArea,
			Point(rect.x, rect.y + rect.height + 20),
			FONT_HERSHEY_SIMPLEX,
			0.5, color, 2);
	}

	// Giai phong bo nho an toan trong cung DLL cua OpenCV
	cvReleaseMemStorage(&storage);
}

int main()
{
	VideoCapture cap(0);

	if (!cap.isOpened())
	{
		cout << "Khong mo duoc camera!" << endl;
		return -1;
	}

	cap.set(CV_CAP_PROP_FRAME_WIDTH, 640);
	cap.set(CV_CAP_PROP_FRAME_HEIGHT, 480);

	Mat frame, hsv;
	Mat maskRed1, maskRed2, maskTomato;
	Mat maskCarrot;

	Mat kernel = getStructuringElement(MORPH_ELLIPSE, Size(5, 5));

	while (true)
	{
		cap >> frame;

		if (frame.empty())
			break;

		cvtColor(frame, hsv, CV_BGR2HSV);

		// 1. LOC MAU DO - CA CHUA (0..8 va 170..179)
		inRange(hsv, Scalar(0, 100, 70), Scalar(8, 255, 255), maskRed1);
		inRange(hsv, Scalar(170, 100, 70), Scalar(179, 255, 255), maskRed2);
		bitwise_or(maskRed1, maskRed2, maskTomato);

		// 2. LOC MAU CAM - CA ROT (10..25)
		inRange(hsv, Scalar(10, 100, 80), Scalar(25, 255, 255), maskCarrot);

		// 3. XU LY NHIEU
		morphologyEx(maskTomato, maskTomato, MORPH_OPEN, kernel);
		morphologyEx(maskTomato, maskTomato, MORPH_CLOSE, kernel);

		morphologyEx(maskCarrot, maskCarrot, MORPH_OPEN, kernel);
		morphologyEx(maskCarrot, maskCarrot, MORPH_CLOSE, kernel);

		// 4. NHAN DANG DOI TUONG
		detectObjects(maskTomato, frame, "Tomato", Scalar(0, 0, 255));
		detectObjects(maskCarrot, frame, "Carrot", Scalar(0, 165, 255));

		// 5. HIEN THI
		imshow("Camera", frame);
		imshow("Mask Tomato", maskTomato);
		imshow("Mask Carrot", maskCarrot);

		if (waitKey(30) == 27)
			break;
	}

	cap.release();
	destroyAllWindows();

	return 0;
}