/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 * 
 *   http://www.apache.org/licenses/LICENSE-2.0
 * 
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */
package org.apache.sysds.runtime.io;

import java.io.IOException;
import java.io.InputStream;
import java.util.Arrays;
import java.util.Comparator;
import java.util.Objects;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.parquet.column.ColumnDescriptor;
import org.apache.parquet.column.ColumnReader;
import org.apache.parquet.column.impl.ColumnReadStoreImpl;
import org.apache.parquet.column.page.PageReadStore;
import org.apache.parquet.hadoop.ParquetFileReader;
import org.apache.parquet.hadoop.metadata.FileMetaData;
import org.apache.parquet.hadoop.util.HadoopInputFile;
import org.apache.parquet.io.api.Converter;
import org.apache.parquet.io.api.GroupConverter;
import org.apache.parquet.io.api.PrimitiveConverter;
import org.apache.parquet.schema.LogicalTypeAnnotation;
import org.apache.parquet.schema.LogicalTypeAnnotation.DateLogicalTypeAnnotation;
import org.apache.parquet.schema.LogicalTypeAnnotation.IntLogicalTypeAnnotation;
import org.apache.parquet.schema.LogicalTypeAnnotation.TimeLogicalTypeAnnotation;
import org.apache.parquet.schema.LogicalTypeAnnotation.TimestampLogicalTypeAnnotation;
import org.apache.parquet.schema.MessageType;
import org.apache.parquet.schema.PrimitiveType;
import org.apache.parquet.schema.PrimitiveType.PrimitiveTypeName;
import org.apache.parquet.schema.Type;
import org.apache.parquet.schema.Type.Repetition;
import org.apache.sysds.common.Types.ValueType;
import org.apache.sysds.conf.ConfigurationManager;
import org.apache.sysds.runtime.DMLRuntimeException;
import org.apache.sysds.runtime.frame.data.FrameBlock;
import org.apache.sysds.runtime.frame.data.columns.ABooleanArray;
import org.apache.sysds.runtime.frame.data.columns.Array;
import org.apache.sysds.runtime.frame.data.columns.ArrayFactory;
import org.apache.sysds.runtime.frame.data.columns.OptionalArray;
import org.apache.sysds.runtime.util.HDFSTool;
import org.apache.sysds.runtime.util.UtilFunctions;

/**
 * Single-threaded frame parquet reader.
 *
 * Decodes through parquet-mr's column API ({@link ColumnReadStoreImpl}/{@link ColumnReader}) directly into
 * pre-allocated typed column arrays. The output frame is constructed from the filled arrays without copying. Columns
 * whose parquet physical type does not match the requested frame value type are converted per cell instead.
 * Temporal annotations require a matching integer destination and expose the stored values directly.
 */
public class FrameReaderParquet extends FrameReader {

	@Override
	public FrameBlock readFrameFromHDFS(String fname, ValueType[] schema, long rlen, long clen) throws IOException {
		return readFrameFromHDFS(fname, schema, null, rlen, clen);
	}

	@Override
	public FrameBlock readFrameFromHDFS(String fname, long rlen, long clen) throws IOException {
		return readFrameFromHDFS(fname, getDefSchema(clen), rlen, clen);
	}

	/**
	 * Reads a Parquet file from HDFS and converts it into a FrameBlock.
	 *
	 * @param fname  The HDFS file path to the Parquet file.
	 * @param schema The expected data types of the columns.
	 * @param names  The requested names, or null to prefer default names and otherwise use footer order.
	 * @param rlen   The expected number of rows.
	 * @param clen   The expected number of columns.
	 * @return A FrameBlock containing the data read from the Parquet file.
	 */
	@Override
	public FrameBlock readFrameFromHDFS(String fname, ValueType[] schema, String[] names, long rlen, long clen)
		throws IOException, DMLRuntimeException {
		Configuration conf = ConfigurationManager.getCachedJobConf();
		Path path = new Path(fname);
		if(!HDFSTool.existsFileOnHDFS(path.toString()))
			throw new IOException("File does not exist on HDFS: " + fname);

		ValueType[] lschema = createOutputSchema(schema, clen);
		FileSystem fs = IOUtilFunctions.getFileSystem(path);
		Path[] files = IOUtilFunctions.getSequenceFilePaths(fs, path);
		Arrays.sort(files, Comparator.comparing(Path::getName));
		String[] lnames = names == null ? getDefColNames(clen) : createOutputNames(names, clen);
		PrimitiveType[] sourceTypes = null;
		if(files.length > 0 && (names == null || files.length > 1)) {
			MessageType first = readFooterSchema(files[0], conf);
			if(names == null && !Arrays.stream(lnames).allMatch(first::containsField)) {
				if(first.getFieldCount() < clen)
					throw new IOException("Expected " + clen + " Parquet columns in " + files[0] + ", found "
						+ first.getFieldCount());
				for(int c = 0; c < clen; c++)
					lnames[c] = first.getFieldName(c);
			}
			if(files.length > 1) {
				sourceTypes = new PrimitiveType[lnames.length];
				for(int c = 0; c < lnames.length; c++)
					sourceTypes[c] = validateDecodable(first, lnames[c], lschema[c], files[0]).getPrimitiveType();
			}
		}

		Object[] dest = new Object[(int) clen];
		ABooleanArray[] present = new ABooleanArray[(int) clen];
		for(int c = 0; c < clen; c++) {
			dest[c] = ArrayFactory.allocateBacking(lschema[c], (int) rlen);
			if(rlen > 0 && !(dest[c] instanceof String[])) {
				present[c] = ArrayFactory.allocateBoolean((int) rlen);
				present[c].fill(true);
			}
		}

		readParquetFrameFromHDFS(files, conf, dest, present, lschema, lnames, sourceTypes, rlen);

		// zero-row output stays a schema-only frame (no zero-length column arrays)
		if(rlen == 0)
			return new FrameBlock(lschema, lnames, 0);

		Array<?>[] columns = new Array<?>[(int) clen];
		for(int c = 0; c < clen; c++) {
			columns[c] = ArrayFactory.create(lschema[c], dest[c]);
			if(present[c] != null && !present[c].isAllTrue())
				columns[c] = new OptionalArray<>(columns[c], present[c]);
		}
		return new FrameBlock(columns, lnames);
	}

	private static MessageType readFooterSchema(Path path, Configuration conf) throws IOException {
		try(ParquetFileReader reader = ParquetFileReader.open(HadoopInputFile.fromPath(path, conf))) {
			return reader.getFooter().getFileMetaData().getSchema();
		}
	}

	/**
	 * Reads an entire Parquet file (or directory of part files) into the pre-allocated column backing arrays. Part
	 * files, if any, are read sequentially in name order.
	 *
	 * @param files  The Parquet files in name order.
	 * @param conf   The Hadoop configuration.
	 * @param dest   The per-column backing arrays to populate.
	 * @param present Presence masks for primitive output columns.
	 * @param schema The value types of the output columns.
	 * @param names  The names of the output columns.
	 * @param sourceTypes Projected types in the first part for multipart reads.
	 * @param rlen   The expected number of rows.
	 */
	protected void readParquetFrameFromHDFS(Path[] files, Configuration conf, Object[] dest, ABooleanArray[] present,
		ValueType[] schema, String[] names, PrimitiveType[] sourceTypes, long rlen) throws IOException {
		long off = 0;
		for(Path file : files)
			off += readSingleParquetFile(file, conf, dest, present, schema, names, sourceTypes, rlen, (int) off);
		if(off != rlen)
			throw new IOException("Mismatch in row count: expected " + rlen + ", but got " + off);
	}

	/**
	 * Decodes a single Parquet file into the column backing arrays at the given row offset, one row group at a time and
	 * column-at-a-time within each row group. Thread-safe for distinct row ranges, so the parallel reader assigns each
	 * file its own offset and shares the output arrays.
	 *
	 * @param path      The HDFS path to the Parquet file.
	 * @param conf      The Hadoop configuration.
	 * @param dest      The per-column backing arrays to populate.
	 * @param present   Presence masks for primitive output columns.
	 * @param schema    The value types of the output columns.
	 * @param names     The names of the output columns.
	 * @param sourceTypes Projected types in the first part for multipart reads.
	 * @param rlen      The total number of output rows (exclusive upper bound of this file's rows).
	 * @param rowOffset The row offset of this file's first row.
	 * @return The number of rows read.
	 */
	protected int readSingleParquetFile(Path path, Configuration conf, Object[] dest, ABooleanArray[] present,
		ValueType[] schema, String[] names, PrimitiveType[] sourceTypes, long rlen, int rowOffset) throws IOException {
		final int ncol = schema.length;
		try(ParquetFileReader reader = ParquetFileReader.open(HadoopInputFile.fromPath(path, conf))) {
			FileMetaData meta = reader.getFooter().getFileMetaData();
			MessageType parquetSchema = meta.getSchema();
			String createdBy = meta.getCreatedBy();

			// map each requested frame column (by name) to its parquet column descriptor
			final ColumnDescriptor[] descs = new ColumnDescriptor[ncol];
			for(int c = 0; c < ncol; c++) {
				descs[c] = validateDecodable(parquetSchema, names[c], schema[c], path);
				PrimitiveType type = descs[c].getPrimitiveType();
				if(sourceTypes != null && (type.getPrimitiveTypeName() != sourceTypes[c].getPrimitiveTypeName()
					|| !Objects.equals(multipartLogicalType(type), multipartLogicalType(sourceTypes[c]))))
					throw new IOException("Incompatible Parquet column " + names[c] + " in " + path + ": expected "
						+ sourceTypes[c] + ", found " + type);
			}

			GroupConverter root = dummyConverter(parquetSchema.getFieldCount());
			int off = rowOffset;
			PageReadStore pages;
			while((pages = reader.readNextRowGroup()) != null) {
				int nrow = (int) pages.getRowCount();
				if(off + nrow > rlen)
					throw new IOException(
						"Mismatch in row count: expected " + rlen + ", but got at least " + (off + nrow));
				ColumnReadStoreImpl store = new ColumnReadStoreImpl(pages, root, parquetSchema, createdBy);
				for(int c = 0; c < ncol; c++) {
					ColumnReader creader = store.getColumnReader(descs[c]);
					int maxDef = descs[c].getMaxDefinitionLevel();
					PrimitiveTypeName ptype = descs[c].getPrimitiveType().getPrimitiveTypeName();
					if(directDecodable(ptype, schema[c]))
						decodeColumnInto(creader, maxDef, nrow, ptype, dest[c], present[c], off);
					else
						decodeColumnConvert(creader, maxDef, nrow, ptype, schema[c], dest[c], present[c], off);
				}
				off += nrow;
			}
			return off - rowOffset;
		}
	}

	private static LogicalTypeAnnotation multipartLogicalType(PrimitiveType type) {
		LogicalTypeAnnotation logical = type.getLogicalTypeAnnotation();
		PrimitiveTypeName physical = type.getPrimitiveTypeName();
		// Parquet's signed integer primitives imply their full-width signed annotation.
		if(logical instanceof IntLogicalTypeAnnotation integer && integer.isSigned()
			&& ((physical == PrimitiveTypeName.INT32 && integer.getBitWidth() == 32)
				|| (physical == PrimitiveTypeName.INT64 && integer.getBitWidth() == 64)))
			return null;
		return logical;
	}

	/**
	 * Resolve a requested flat column and check its physical and logical types before decoding.
	 */
	private static ColumnDescriptor validateDecodable(MessageType parquetSchema, String name, ValueType vt, Path path)
		throws IOException {
		if(!parquetSchema.containsField(name))
			throw new IOException("Column not found in Parquet schema: " + name + " in " + path);
		Type t = parquetSchema.getType(name);
		if(!t.isPrimitive() || t.isRepetition(Repetition.REPEATED))
			throw new IOException("Nested Parquet columns are not supported: " + name + " in " + path);
		LogicalTypeAnnotation logical = t.getLogicalTypeAnnotation();
		PrimitiveTypeName ptype = t.asPrimitiveType().getPrimitiveTypeName();
		if(!isSupportedLogicalType(logical, ptype, vt))
			throw new IOException("Unsupported Parquet logical type " + logical + " for column: " + name + " in " + path);
		switch(ptype) {
			case INT32:
			case INT64:
			case FLOAT:
			case DOUBLE:
			case BOOLEAN:
			case BINARY:
				return parquetSchema.getColumnDescription(new String[] {name});
			default:
				throw new IOException("Unsupported Parquet type " + ptype + " for column: " + name + " in " + path);
		}
	}

	private static boolean isSupportedLogicalType(LogicalTypeAnnotation logical, PrimitiveTypeName ptype, ValueType vt) {
		if(logical instanceof DateLogicalTypeAnnotation || logical instanceof TimeLogicalTypeAnnotation
			|| logical instanceof TimestampLogicalTypeAnnotation)
			return (ptype == PrimitiveTypeName.INT32 || ptype == PrimitiveTypeName.INT64) && directDecodable(ptype, vt);
		if(logical instanceof IntLogicalTypeAnnotation integer)
			// Only unsigned 8- and 16-bit values fit in their signed INT32 carrier.
			return integer.isSigned() || integer.getBitWidth() < 32;
		return logical == null || logical.equals(LogicalTypeAnnotation.stringType())
			|| logical.equals(LogicalTypeAnnotation.enumType()) || logical.equals(LogicalTypeAnnotation.jsonType());
	}

	/**
	 * Whether the parquet physical type is the one the frame value type's backing array stores, i.e. the column can be
	 * decoded through the typed direct path without per-value conversion.
	 */
	private static boolean directDecodable(PrimitiveTypeName ptype, ValueType vt) {
		switch(ptype) {
			case INT32:
				return vt == ValueType.INT32;
			case INT64:
				return vt == ValueType.INT64;
			case FLOAT:
				return vt == ValueType.FP32;
			case DOUBLE:
				return vt == ValueType.FP64;
			case BOOLEAN:
				return vt == ValueType.BOOLEAN;
			default:
				return vt == ValueType.STRING; // BINARY
		}
	}

	/**
	 * Decode one parquet column into its backing array. Primitive columns track nulls in the presence mask.
	 */
	private static void decodeColumnInto(ColumnReader creader, int maxDef, int nrow, PrimitiveTypeName ptype,
		Object dest, ABooleanArray present, int off) {
		final int end = off + nrow;
		switch(ptype) {
			case INT32: {
				int[] a = (int[]) dest;
				for(int r = off; r < end; r++) {
					if(creader.getCurrentDefinitionLevel() == maxDef)
						a[r] = creader.getInteger();
					else
						present.set(r, false);
					creader.consume();
				}
				break;
			}
			case INT64: {
				long[] a = (long[]) dest;
				for(int r = off; r < end; r++) {
					if(creader.getCurrentDefinitionLevel() == maxDef)
						a[r] = creader.getLong();
					else
						present.set(r, false);
					creader.consume();
				}
				break;
			}
			case FLOAT: {
				float[] a = (float[]) dest;
				for(int r = off; r < end; r++) {
					if(creader.getCurrentDefinitionLevel() == maxDef)
						a[r] = creader.getFloat();
					else
						present.set(r, false);
					creader.consume();
				}
				break;
			}
			case DOUBLE: {
				double[] a = (double[]) dest;
				for(int r = off; r < end; r++) {
					if(creader.getCurrentDefinitionLevel() == maxDef)
						a[r] = creader.getDouble();
					else
						present.set(r, false);
					creader.consume();
				}
				break;
			}
			case BOOLEAN: {
				boolean[] a = (boolean[]) dest;
				for(int r = off; r < end; r++) {
					if(creader.getCurrentDefinitionLevel() == maxDef)
						a[r] = creader.getBoolean();
					else
						present.set(r, false);
					creader.consume();
				}
				break;
			}
			default: { // BINARY
				String[] a = (String[]) dest;
				for(int r = off; r < end; r++) {
					if(creader.getCurrentDefinitionLevel() == maxDef)
						a[r] = creader.getBinary().toStringUsingUTF8();
					creader.consume();
				}
				break;
			}
		}
	}

	/**
	 * Decode one parquet column whose physical type does not match the frame value type. Present values use the same
	 * conversion as {@link FrameBlock#set(int, int, Object)}. Missing values are preserved.
	 */
	private static void decodeColumnConvert(ColumnReader creader, int maxDef, int nrow, PrimitiveTypeName ptype,
		ValueType vt, Object dest, ABooleanArray present, int off) {
		final int end = off + nrow;
		for(int r = off; r < end; r++) {
			if(creader.getCurrentDefinitionLevel() == maxDef)
				setConverted(dest, vt, r, readValue(creader, ptype));
			else if(present != null)
				present.set(r, false);
			creader.consume();
		}
	}

	private static Object readValue(ColumnReader creader, PrimitiveTypeName ptype) {
		switch(ptype) {
			case INT32:
				return creader.getInteger();
			case INT64:
				return creader.getLong();
			case FLOAT:
				return creader.getFloat();
			case DOUBLE:
				return creader.getDouble();
			case BOOLEAN:
				return creader.getBoolean();
			default:
				return creader.getBinary().toStringUsingUTF8(); // BINARY
		}
	}

	/**
	 * Store one converted value into the backing array of the given value type.
	 */
	private static void setConverted(Object dest, ValueType vt, int r, Object val) {
		Object converted = UtilFunctions.objectToObject(vt, val);
		if(converted == null)
			return;
		switch(vt) {
			case FP64:
				((double[]) dest)[r] = (Double) converted;
				break;
			case FP32:
				((float[]) dest)[r] = (Float) converted;
				break;
			case INT64:
			case HASH64:
				((long[]) dest)[r] = (Long) converted;
				break;
			case UINT4:
			case UINT8:
			case INT32:
			case HASH32:
				((int[]) dest)[r] = (Integer) converted;
				break;
			case BOOLEAN:
				((boolean[]) dest)[r] = (Boolean) converted;
				break;
			case CHARACTER:
				((char[]) dest)[r] = (Character) converted;
				break;
			default:
				((String[]) dest)[r] = (String) converted;
				break;
		}
	}

	/** No-op converter tree; the column API requires one, but values are pulled via the typed getters. */
	private static GroupConverter dummyConverter(int nFields) {
		final PrimitiveConverter[] leaves = new PrimitiveConverter[nFields];
		for(int i = 0; i < nFields; i++)
			leaves[i] = new PrimitiveConverter() {
			};
		return new GroupConverter() {
			@Override
			public Converter getConverter(int fieldIndex) {
				return leaves[fieldIndex];
			}

			@Override
			public void start() {
			}

			@Override
			public void end() {
			}
		};
	}

	//not implemented
	@Override
	public FrameBlock readFrameFromInputStream(InputStream is, ValueType[] schema, String[] names, long rlen, long clen)
			throws IOException, DMLRuntimeException {
		throw new UnsupportedOperationException("Unimplemented method 'readFrameFromInputStream'");
	}
}
