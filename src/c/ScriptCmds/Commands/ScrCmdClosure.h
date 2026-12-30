#pragma once

#include "ScriptCommandImpl.h"
#include "ScriptCommandDefines.h"

SCR_COMMAND_CLASSDEF(Closure)
{
public:
	SCR_HELP_STRING(
		"This kernel will apply a dilation followed by an erosion.\n"
		"\timageIn = This is a one to five dimensional array. The first three dimensions are treated as spatial.\n"
		"\t\tThe spatial dimensions will have the kernel applied. The last two dimensions will determine\n"
		"\t\thow to stride or jump to the next spatial block.\n"
		"\n"
		"\tkernel = This is a one to three dimensional array that will be used to determine neighborhood operations.\n"
		"\t\tIn this case, the positions in the kernel that do not equal zeros will be evaluated.\n"
		"\t\tIn other words, this can be viewed as the structuring element used for both the dilation and the erosion.\n"
		"\t\tNon-zero kernel values multiply the corresponding pixel values before evaluation (use 0/1 for a plain structuring element).\n"
		"\n"
		"\tnumIterations (optional) =  This is the number of dilations to run, followed by the same number of erosions.\n"
		"\t\tThe dilate/erode pair is not repeated; all of the dilations are applied before any of the erosions.\n"
		"\t\tThis approximates a closure with a larger structuring element and closes larger gaps and holes.\n"
		"\t\tCan be empty an array [].\n"
		"\n"
		"\tdevice (optional) = Use this if you have multiple devices and want to select one explicitly.\n"
		"\t\tSetting this to [] allows the algorithm to either pick the best device and/or will try to split\n"
		"\t\tthe data across multiple devices.\n"
		"\n"
		"\timageOut = This will be an array of the same type and shape as the input array.");
};

