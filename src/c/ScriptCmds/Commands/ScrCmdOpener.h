#pragma once

#include "ScriptCommandImpl.h"
#include "ScriptCommandDefines.h"

SCR_COMMAND_CLASSDEF(Opener)
{
public:
	SCR_HELP_STRING("This kernel will erode follow by a dilation.\n"
					"\timageIn = This is a one to five dimensional array. The first three dimensions are treated as spatial.\n"
					"\t\tThe spatial dimensions will have the kernel applied. The last two dimensions will determine\n"
					"\t\thow to stride or jump to the next spatial block.\n"
					"\n"
					"\tkernel = This is a one to three dimensional array that will be used to determine neighborhood operations.\n"
					"\t\tIn this case, the positions in the kernel that do not equal zeros will be evaluated.\n"
					"\t\tIn other words, this can be viewed as the structuring element used for both the erosion and the dilation.\n"
					"\t\tNon-zero kernel values multiply the corresponding pixel values before evaluation (use 0/1 for a plain structuring element).\n"
					"\n"
					"\tnumIterations (optional) =  This is the number of erosions to run, followed by the same number of dilations.\n"
					"\t\tThe erode/dilate pair is not repeated; all of the erosions are applied before any of the dilations.\n"
					"\t\tThis approximates an opening with a larger structuring element and removes larger bright structures.\n"
					"\t\tCan be empty an array [].\n"
					"\n"
					"\tdevice (optional) = Use this if you have multiple devices and want to select one explicitly.\n"
					"\t\tSetting this to [] allows the algorithm to either pick the best device and/or will try to split\n"
					"\t\tthe data across multiple devices.\n"
					"\n"
					"\timageOut = This will be an array of the same type and shape as the input array.\n");
};
